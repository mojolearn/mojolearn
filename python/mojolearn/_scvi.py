# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Engineering notes (lane scvi-2, 2026-11-29). SCVI over its compiled door: every public method is ONE binding
# call (`scvi_call` of the x_sequence bindings, providers/python/scvi_pyapi_door.mojo), which reads this object's
# settings, runs autograd/scvi_model.mojo and writes the fitted attributes. Nothing here computes or validates:
# the constructor stores its arguments (scikit-learn's rule), the door refuses bad values by name. The two
# compiled entries (the device image's and, on a GPU installation, the host image's: the CPU table of
# device="cpu", as Sequential connects it) are connected once at import; the binding call reads the model's
# `device` word and runs on the host image when it asks for the CPU (lane audit-python: the route was chosen here,
# per call, by a Python lookup on the device word; now no binding is chosen in Python).
"""scVI, the single-cell variational autoencoder, in Mojolearn."""
from . import _backend
from . import _digest_fields
from . import _digest_rows_neural  # noqa: F401 - SCVI's digest row (lane verify-new-api), before the class
from ._mode import CheckMixin as _CheckMixin

__all__ = ["SCVI"]


def _connect():
    # import-time: the compiled entries, once (glue: binding resolution, no data). A host image that is not built
    # is kept as its refusal text, said when a device="cpu" model first runs.
    errors = (ImportError, AttributeError, ValueError, RuntimeError, TypeError, OSError)
    try:
        entry = _backend.binding("_mojolearn_x_sequence").scvi_call
    except errors as error:
        message = f"mojolearn: SCVI needs the compiled _mojolearn_x_sequence binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message)
        return entry, None
    host = None
    if _backend.vendor() != "cpu":
        try:
            host = _backend.load_host_module("_mojolearn_x_sequence_host").scvi_call
        except errors as error:
            host = type(error).__name__ + ": " + str(error)
    return entry, host


_CALL, _HOST = _connect()


class SCVI:
    """scVI: a variational autoencoder for single-cell RNA counts, as ``scvi.model.SCVI``.

    Each cell's counts are encoded into a low-dimensional latent space; a decoder maps the latent
    position (and the cell's batch) back to the parameters of a zero-inflated negative binomial,
    negative binomial or Poisson distribution of every gene. Training maximizes the evidence lower
    bound with Adam on minibatches, with a linear warm-up of the KL weight and optional early stopping
    on a held-out set. The whole training runs as compiled programs on the GPU (or the CPU), with the
    same results on every supported GPU.

    Parameters
    ----------
    n_hidden : int, default 128
        Nodes in each hidden layer.
    n_latent : int, default 10
        Dimensionality of the latent space.
    n_layers : int, default 1
        Hidden layers in the encoder and the decoder.
    dropout_rate : float, default 0.1
        Dropout rate of the encoder's layers.
    dispersion : {'gene', 'gene-batch', 'gene-label', 'gene-cell'}, default 'gene'
        Whether the inverse dispersion is constant per gene, per gene and batch, per gene and label,
        or decoded per gene and cell.
    gene_likelihood : {'zinb', 'nb', 'poisson'}, default 'zinb'
        The count distribution (scvi-tools' ``'normal'`` raises ValueError).
    latent_distribution : {'normal', 'ln'}, default 'normal'
        A normal latent space, or a logistic normal one (the softmax of a normal sample).
    use_observed_lib_size : bool, default True
        Use each cell's observed log total count as its library size; otherwise the library size is a
        latent variable with a per-batch log-normal prior.
    encode_covariates : bool, default False
        Give the batch to the encoder as well as the decoder.
    deeply_inject_covariates : bool, default True
        Give the batch to every hidden layer, not only the first.
    use_batch_norm : {'none', 'encoder', 'decoder', 'both'}, default 'both'
        Where batch normalization is used.
    use_layer_norm : {'none', 'encoder', 'decoder', 'both'}, default 'none'
        Where layer normalization is used.
    max_epochs : int or None, default None
        Training epochs; None is ``min(round(20000 / n_cells * 400), 400)``.
    batch_size : int, default 128
        Cells per minibatch.
    train_size : float or None, default None
        Fraction of the cells used for training (None: 0.9); the rest are held out.
    validation_size : float or None, default None
        Fraction of the cells used for validation; None holds out every cell not trained on.
    shuffle_set_split : bool, default True
        Draw the training and validation cells at random (from ``random_state``) rather than in order.
    early_stopping : bool, default False
        Stop when the validation ELBO has not improved by ``early_stopping_min_delta`` for
        ``early_stopping_patience`` epochs.
    early_stopping_patience : int, default 45
    early_stopping_min_delta : float, default 0.0
    check_val_every_n_epoch : int or None, default None
        Evaluate the validation ELBO every this many epochs (every epoch with early stopping, where a
        value above 1 raises ValueError; never when None and early stopping is off).
    lr : float, default 1e-3
        Adam's learning rate.
    weight_decay : float, default 1e-6
        Adam's (L2) weight decay.
    eps : float, default 0.01
        Adam's epsilon.
    n_epochs_kl_warmup : int or None, default 400
        Epochs over which the KL weight rises linearly from ``min_kl_weight`` to ``max_kl_weight``.
    n_steps_kl_warmup : int or None, default None
        Minibatch steps of the warm-up, used when ``n_epochs_kl_warmup`` is None or 0 (both 0 or None:
        no warm-up, the weight is ``max_kl_weight``).
    max_kl_weight : float, default 1.0
    min_kl_weight : float, default 0.0
    warm_start : bool, default False
        Continue from the fitted parameters on the next ``fit``.
    random_state : int, default 0
        Seed of the initialization, the split, the dropout masks and the samples.
    device : {None, 'gpu', 'cpu'}, default None
        None runs on this installation's device.

    Attributes
    ----------
    params_ : ndarray of shape (n_params,)
        Every fitted parameter and running statistic, in one float32 vector.
    n_genes_ : int
    n_batch_ : int
    n_labels_ : int
    n_epochs_ : int
        Epochs the last fit ran.
    loss_curve_ : ndarray
        Each epoch's mean training loss.
    validation_curve_ : ndarray or None
        Each epoch's validation ELBO (NaN for an epoch not evaluated), or None without validation.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import SCVI
    >>> rng = np.random.default_rng(0)
    >>> X = rng.poisson(2.0, size=(200, 30)).astype(np.float32)
    >>> model = SCVI(n_latent=4, max_epochs=3).fit(X)
    >>> model.get_latent_representation(X).shape
    (200, 4)
    """

    def __init__(self, n_hidden=128, n_latent=10, n_layers=1, dropout_rate=0.1, dispersion="gene",
                 gene_likelihood="zinb", latent_distribution="normal", use_observed_lib_size=True,
                 encode_covariates=False, deeply_inject_covariates=True, use_batch_norm="both",
                 use_layer_norm="none", max_epochs=None, batch_size=128, train_size=None, validation_size=None,
                 shuffle_set_split=True, early_stopping=False, early_stopping_patience=45,
                 early_stopping_min_delta=0.0, check_val_every_n_epoch=None, lr=1e-3, weight_decay=1e-6,
                 eps=0.01, n_epochs_kl_warmup=400, n_steps_kl_warmup=None, max_kl_weight=1.0, min_kl_weight=0.0,
                 warm_start=False, random_state=0, device=None):
        self.n_hidden, self.n_latent, self.n_layers, self.dropout_rate = n_hidden, n_latent, n_layers, dropout_rate
        self.dispersion, self.gene_likelihood, self.latent_distribution = dispersion, gene_likelihood, latent_distribution
        self.use_observed_lib_size, self.encode_covariates = use_observed_lib_size, encode_covariates
        self.deeply_inject_covariates, self.use_batch_norm, self.use_layer_norm = (
            deeply_inject_covariates, use_batch_norm, use_layer_norm)
        self.max_epochs, self.batch_size, self.train_size, self.validation_size = (
            max_epochs, batch_size, train_size, validation_size)
        self.shuffle_set_split, self.early_stopping = shuffle_set_split, early_stopping
        self.early_stopping_patience, self.early_stopping_min_delta = early_stopping_patience, early_stopping_min_delta
        self.check_val_every_n_epoch, self.lr, self.weight_decay, self.eps = check_val_every_n_epoch, lr, weight_decay, eps
        self.n_epochs_kl_warmup, self.n_steps_kl_warmup = n_epochs_kl_warmup, n_steps_kl_warmup
        self.max_kl_weight, self.min_kl_weight, self.warm_start = max_kl_weight, min_kl_weight, warm_start
        self.random_state, self.device = random_state, device

    # `digest_` and `training_digest_` (lane verify-new-api, 2026-12-02): the shared properties of _mode.CheckMixin
    # (one native call each), without CheckMixin's `check`, which answers rows by predict or transform, which this
    # estimator does not have. The digest: `params_`, the fitted sizes and the architecture parameters
    # (python/mojolearn/_digest_rows_neural.py); `training_digest_`: `loss_curve_`, `validation_curve_` and
    # `n_epochs_`. Nothing per call.
    digest_ = vars(_CheckMixin)["digest_"]
    training_digest_ = vars(_CheckMixin)["training_digest_"]

    def fit(self, X, batch=None, labels=None):
        """Train on the counts X (n_cells, n_genes), dense or a CSR sparse matrix, with optional integer batch
        codes and label codes (0, 1, ...; labels are read by ``dispersion='gene-label'``); returns self. A CSR X
        stays sparse: each minibatch is made dense on the device."""
        return _CALL(0, self, (X, batch, labels), _HOST)

    def fit_transform(self, X, batch=None, labels=None):
        """``fit``, then ``get_latent_representation(X, batch)``: the posterior mean, shape (n_cells, n_latent)."""
        return _CALL(6, self, (X, batch, labels), _HOST)

    def get_latent_representation(self, X, batch=None, indices=None, give_mean=True, mc_samples=5000,
                                  batch_size=None, return_dist=False, dataloader=None):
        """Each cell's position in the latent space, as scvi-tools' ``get_latent_representation``.

        Parameters
        ----------
        X : array-like or CSR sparse matrix of shape (n_cells, n_genes)
            The counts.
        batch : array-like of int, optional
            Each cell's batch code.
        give_mean : bool, default True
            The posterior mean (for ``latent_distribution='ln'``, the mean of ``mc_samples`` logistic-normal
            draws); otherwise one sample.
        mc_samples : int, default 5000
            Draws averaged for the mean of a logistic-normal latent space.
        batch_size : int or None, default None
            Cells per pass (None: 1024).
        return_dist : bool, default False
            Return the posterior's mean and variance instead.
        indices, dataloader
            Not offered: pass the cells' rows as X.

        Returns
        -------
        ndarray of shape (n_cells, n_latent), or a pair of them (mean, variance) with ``return_dist``.
        """
        return _CALL(1, self, (X, batch, None, give_mean, mc_samples, 1.0, None, True, batch_size, None, return_dist,
                               (("indices", indices), ("dataloader", dataloader))), _HOST)

    def get_normalized_expression(self, X, batch=None, labels=None, indices=None, transform_batch=None,
                                  gene_list=None, library_size=1, n_samples=1, n_samples_overall=None,
                                  weights=None, batch_size=None, return_mean=True, return_numpy=None,
                                  silent=True, dataloader=None):
        """The decoded expression of each cell, as scvi-tools' ``get_normalized_expression``.

        Parameters
        ----------
        X, batch, labels
            The counts (dense or CSR) and each cell's batch and label codes.
        transform_batch : int, sequence of int or None, default None
            Decode every cell as this batch, or average over these batches; None decodes each cell as its own.
        gene_list : sequence of int, boolean mask or None, default None
            The genes returned (positions, or a mask of n_genes), in the model's gene order.
        library_size : float or 'latent', default 1
            Scale the frequencies to this library size, or return the rates at the cell's own library size.
        n_samples : int, default 1
            Posterior samples.
        return_mean : bool, default True
            Average the samples; otherwise every sample.
        batch_size : int or None, default None
            Cells per pass (None: 1024).
        silent : bool, default True
            There is no progress bar.
        indices, n_samples_overall, weights, dataloader
            Not offered (``return_numpy=False`` neither: the result is an array).

        Returns
        -------
        ndarray of shape (n_cells, n_genes_kept), or (n_samples, n_cells, n_genes_kept) for several samples
        without ``return_mean``.
        """
        return _CALL(2, self, (X, batch, labels, True, n_samples, library_size, transform_batch, return_mean,
                               batch_size, gene_list, False,
                               (("indices", indices), ("n_samples_overall", n_samples_overall), ("weights", weights),
                                ("return_numpy", return_numpy), ("dataloader", dataloader))), _HOST)

    def posterior_predictive_sample(self, X, batch=None, labels=None, indices=None, n_samples=1, gene_list=None,
                                    batch_size=None, dataloader=None):
        """Counts drawn from the fitted model for each cell, as scvi-tools' ``posterior_predictive_sample``.

        Parameters
        ----------
        X, batch, labels
            The counts (dense or CSR) and each cell's batch and label codes.
        n_samples : int, default 1
            Samples per cell.
        gene_list : sequence of int, boolean mask or None, default None
            The genes returned (positions, or a mask of n_genes), in the model's gene order.
        batch_size : int or None, default None
            Cells per pass (None: 1024).
        indices, dataloader
            Not offered: pass the cells' rows as X.

        Returns
        -------
        ndarray of shape (n_cells, n_genes_kept), or (n_cells, n_genes_kept, n_samples) for several samples
        (scvi-tools' layout; a dense array where scvi-tools returns a sparse one).
        """
        return _CALL(3, self, (X, batch, labels, True, n_samples, 1.0, None, True, batch_size, gene_list, False,
                               (("indices", indices), ("dataloader", dataloader))), _HOST)

    def get_elbo(self, X, batch=None, labels=None, indices=None, batch_size=None, return_mean=True,
                 dataloader=None):
        """The evidence lower bound, as scvi-tools' ``get_elbo``: the mean over cells (or each cell's, without
        ``return_mean``) of minus the reconstruction loss and the KL divergence; higher is better."""
        return _CALL(4, self, (X, batch, labels, True, 1, 1.0, None, return_mean, batch_size, None, False,
                               (("indices", indices), ("dataloader", dataloader))), _HOST)

    def get_reconstruction_error(self, X, batch=None, labels=None, indices=None, batch_size=None,
                                 return_mean=True, dataloader=None):
        """The reconstruction loss, as scvi-tools' ``get_reconstruction_error`` returns it: a dict
        ``{'reconstruction_loss': value}``, the mean over cells (or each cell's) of the counts' negative
        log-likelihood given one posterior sample; lower is better."""
        return _CALL(5, self, (X, batch, labels, True, 1, 1.0, None, return_mean, batch_size, None, False,
                               (("indices", indices), ("dataloader", dataloader))), _HOST)

    def get_marginal_ll(self, X, batch=None, labels=None, indices=None, n_mc_samples=1000, batch_size=None,
                        return_mean=True, n_mc_samples_per_pass=1, dataloader=None):
        """The marginal log-likelihood of each cell's counts, estimated by importance sampling, as scvi-tools'
        ``get_marginal_ll``.

        For each cell, ``n_mc_samples`` latent samples are drawn from the encoder's posterior and the estimate is
        ``logsumexp_s(log p(x | z_s, l_s) + log p(z_s) - log q(z_s | x) [+ log p(l_s) - log q(l_s | x)]) -
        log(n_mc_samples)`` (the library terms with a latent library size). Higher is better. With
        ``latent_distribution='ln'`` the densities are those of the untransformed normal sample.

        Parameters
        ----------
        X, batch, labels
            The counts (dense or CSR) and each cell's batch and label codes.
        n_mc_samples : int, default 1000
            Posterior samples per cell.
        batch_size : int or None, default None
            Cells per pass (None: 1024).
        return_mean : bool, default True
            Return the mean over cells; False returns each cell's estimate.
        n_mc_samples_per_pass : int, default 1
            Samples drawn together in one pass over a batch of cells; a value above ``n_mc_samples`` is taken as
            ``n_mc_samples``. As in scvi-tools, ``ceil(n_mc_samples / n_mc_samples_per_pass)`` passes are made.
        indices, dataloader
            Not offered: pass the cells' rows as X.

        Returns
        -------
        float, or ndarray of shape (n_cells,) without ``return_mean``.

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn import SCVI
        >>> X = np.random.default_rng(0).poisson(2.0, size=(100, 20)).astype(np.float32)
        >>> model = SCVI(n_latent=4, max_epochs=2).fit(X)
        >>> ll = model.get_marginal_ll(X, n_mc_samples=50)
        """
        return _CALL(7, self, (X, batch, labels, True, n_mc_samples, 1.0, None, return_mean, batch_size, None, False,
                               (("indices", indices), ("dataloader", dataloader)), n_mc_samples_per_pass), _HOST)

    def get_state(self):
        """The fitted model as a dict of plain values and arrays.

        Returns
        -------
        dict
            ``init_params`` (the constructor's parameters), ``params`` (every fitted parameter, a copy),
            ``n_genes``, ``n_batch``, ``n_labels``, ``n_epochs``, ``loss_curve`` and ``validation_curve``.
            :meth:`set_state` restores it; the estimator also pickles.

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn import SCVI
        >>> X = np.random.default_rng(0).poisson(2.0, size=(100, 20)).astype(np.float32)
        >>> state = SCVI(n_latent=4, max_epochs=2).fit(X).get_state()
        >>> SCVI().set_state(state).get_latent_representation(X).shape
        (100, 4)
        """
        return _CALL(8, self, (), _HOST)

    def set_state(self, state):
        """Restore a model from the dict :meth:`get_state` returned; returns self. The parameters' count is
        checked against the settings before anything changes."""
        return _CALL(9, self, (state,), _HOST)

    def save(self, dir_path, prefix=None, overwrite=False, save_anndata=False, **kwargs):
        """Save the fitted model to a directory, as scvi-tools' ``SCVI.save``.

        Writes ``dir_path/model.npz`` (``dir_path/<prefix>model.npz`` with a prefix), creating the
        directory: the settings and every fitted parameter, the content of :meth:`get_state`, in an
        uncompressed NumPy ``.npz`` file without pickled objects. scvi-tools' own ``model.pt`` file is
        a PyTorch file and is not written or read here.

        Parameters
        ----------
        dir_path : str or path-like
            The directory to save into.
        prefix : str or None, default None
            Prefix of the file name.
        overwrite : bool, default False
            Replace an existing file; otherwise an existing file raises ValueError.
        save_anndata : bool, default False
            Must be False: this estimator takes arrays, not an AnnData (write that with its own
            ``write_h5ad``); True raises ValueError.

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn import SCVI
        >>> X = np.random.default_rng(0).poisson(2.0, size=(100, 20)).astype(np.float32)
        >>> SCVI(n_latent=4, max_epochs=2).fit(X).save("scvi_model", overwrite=True)
        >>> SCVI.load("scvi_model").get_latent_representation(X).shape
        (100, 4)
        """
        return _CALL(10, self, (dir_path, prefix, overwrite, save_anndata, kwargs), _HOST)

    @classmethod
    def load(cls, dir_path, adata=None, *, prefix=None, device=None, **kwargs):
        """Load a model written by :meth:`save`, as scvi-tools' ``SCVI.load``.

        Parameters
        ----------
        dir_path : str or path-like
            The directory :meth:`save` wrote.
        adata : None
            Must be None: this estimator takes the counts in its methods, not an AnnData.
        prefix : str or None, default None
            The prefix given to :meth:`save`.
        device : {None, 'gpu', 'cpu'}, default None
            The loaded estimator's ``device``; None keeps the saved one.

        Returns
        -------
        SCVI
            The fitted estimator.
        """
        return _CALL(11, cls, (dir_path, adata, prefix, device, kwargs), _HOST)


# glue: once, the class's rows of the digest tables (CheckMixin declares only its own subclasses)
_digest_fields.declare(SCVI)
