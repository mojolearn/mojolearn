# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LanguageModel (lane p090n-bytelm, 2026-12-01): the decoder language model of LanguageModelConfig as a compiled
# Sequential of the existing public layers, as UNet is. One binding call: the Sequential door's "language_model"
# operation (bindings/sequential_language_model_unpack.mojo) admits the arguments, constructs the Sequential, appends
# every layer with Sequential.add's own body, compiles it and copies the registry's parameters in. Nothing here
# computes, loops or validates. The call context is the Sequential context plus the config class, which the door's
# admission uses to admit the config by exact type (bindings/sequential_admission_door.mojo).
from ._x_sequence_model import Sequential, _SEQUENTIAL_ENTRY, _SEQUENTIAL_CONTEXT
from ._byte_lm_config import ByteLanguageModelConfig

__all__ = ["LanguageModel"]

_LANGUAGE_MODEL_CONTEXT = dict(_SEQUENTIAL_CONTEXT, language_model_config_class=ByteLanguageModelConfig)


def LanguageModel(config=None, *, parameters=None, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                  numeric_mode=None, device=None, ignore_index=None):
    """Build a decoder language model as a compiled :class:`Sequential`.

    The model of :class:`LanguageModelConfig`: a token embedding, then
    ``n_layers`` decoder blocks (each: RMSNorm with eps 1e-6, causal
    grouped-query self-attention with rotary position embeddings of
    theta 10000, a residual connection, RMSNorm, a SwiGLU MLP and a
    residual connection, all without biases), then an output head that is
    not tied to the embedding and has no final norm. It is the
    architecture of a Llama decoder, and of
    :class:`LanguageModelTrainer`.

    The model is compiled with ``loss="token_cross_entropy"`` (the mean
    cross-entropy over every predicted token) and ``optimizer="adamw"``
    at a constant learning rate. Train it with :meth:`Sequential.fit` or
    :meth:`Sequential.train_step` on ``X = ids[:, :length]`` and
    ``y = ids[:, 1:]``; :meth:`Sequential.evaluate` gives the loss
    without training, :meth:`Sequential.predict` the logits of every
    position and :meth:`Sequential.next_tokens` the greedy next token of
    every row.

    Parameters
    ----------
    config : LanguageModelConfig or None, default None
        The model's dimensions; None uses the defaults. ``length`` is the
        number of token ids of one sample (the model's ``input_shape``);
        ``batch`` is not part of the model (any number of rows can be
        given). ``chunked_lm_head_v2`` changes nothing here: the model's
        loss never forms the full logits.
    parameters : array-like or dict or None, default None
        Initial parameters, as :class:`LanguageModelTrainer` takes them:
        one flat float32 vector of ``config.n_total`` values in the order of
        ``LanguageModelTrainer.parameter_registry(config)``, or a dict of
        every registry name (``"embed"``, ``"block0.w_q"``, ...,
        ``"lm_head"``) to its tensor. None draws the seeded initialization
        of the first :meth:`Sequential.fit` or
        :meth:`Sequential.train_step`.
    lr : float, default 1e-3
        AdamW learning rate.
    betas : tuple of float, default (0.9, 0.999)
        AdamW moment decay rates.
    eps : float, default 1e-8
        AdamW epsilon.
    weight_decay : float, default 0.01
        AdamW decoupled weight decay.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode. None uses the library default.
    device : str or None, default None
        Device of the model, as for :class:`Sequential`.
    ignore_index : int or None, default None
        A target token id that adds nothing to the loss or the gradient, as
        PyTorch's ``ignore_index`` (commonly -100 for padding); the mean is
        over the other targets of the batch, and a batch whose targets are
        all ignored has a NaN loss. None ignores no target. Passed to
        :meth:`Sequential.compile`.

    Returns
    -------
    Sequential
        The compiled model, with ``input_shape=(length,)``. Its parameters
        are named as :meth:`Sequential.state_dict` names them: ``0.weight``
        (the embedding), ``<i>.input_layernorm.weight``,
        ``<i>.q_proj.weight`` and the other tensors of decoder block ``i``
        (layers 1 to ``n_layers``), and ``<n_layers + 1>.weight`` (the
        head).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> config = mojolearn.LanguageModelConfig(length=16, d_model=32, n_heads=4, n_kv=2, head_dim=8,
    ...                                        intermediate=64, n_layers=2, vocab_size=64)
    >>> model = mojolearn.LanguageModel(config, lr=1e-3)
    >>> rng = np.random.default_rng(0)
    >>> ids = rng.integers(0, 64, (8, 17), dtype=np.int32)
    >>> loss = model.train_step(ids[:, :16], ids[:, 1:])
    >>> greedy = model.next_tokens(ids[:, :16])
    """
    return _SEQUENTIAL_ENTRY(Sequential, "language_model", (config, parameters, lr, betas, eps, weight_decay,
                                                            numeric_mode, device, ignore_index),
                             _LANGUAGE_MODEL_CONTEXT)
