# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`mojolearn.bayes.UserModel`: a target density the caller writes as a captured program (lane nf-usermodels).

Holds its arguments only; `MCMC.run` reads them in the family's one native call (the door
bindings/bayes_usermodel_door.mojo lowers the program there). Nothing here runs per call.
"""

# bayes/usermodel_body.mojo MODEL_USER
_MODEL_USER = 5


class UserModel:
    """A target density you write yourself, as a captured :mod:`mojolearn.ops` program.

    Build the log density with the operations of an inference :class:`mojolearn.ops.Session`, with the unknown
    parameters as the program's inputs and your data as the tensors it reads; capture it, save it, and sample it with
    any sampler of this module. The program runs on the device inside every chain, and its gradient (for
    :class:`HMC` and :class:`NUTS`) is computed from the same program by reverse-mode differentiation: no Python
    function is called while sampling.

    The density is stated on the unconstrained space the samplers move in: write a positive scale as its logarithm
    and add the log-Jacobian yourself (for ``sigma = exp(log_sigma)`` add ``log_sigma``). Constant terms may be left
    out.

    The program may use ``add``, ``sub``, ``mul``, ``div``, ``pow``, ``minimum``, ``maximum``, ``scale``, ``exp``,
    ``log``, ``sqrt``, ``sigmoid``, ``tanh``, ``softplus``, ``abs``, ``sin``, ``cos``, ``reciprocal``, ``relu``,
    ``erf``, ``sum``, ``mean``, ``matmul``, ``transpose``, ``reshape``, ``full`` and ``detach`` on tensors of one or
    two dimensions, and must have one output holding one value.

    Parameters
    ----------
    program : str or os.PathLike, or tuple
        The path a captured program was saved to (:meth:`mojolearn.ops.Program.save`), or the program's record as a
        tuple ``(int_words, float_words, parameters)``. Its inputs (one to four) are the parameters sampled; its
        output is the log density.
    param_names : sequence of str, optional
        The name of each program input in the samples. By default ``"theta"`` for one input, else ``"theta_0"``,
        ``"theta_1"``, ...

    Notes
    -----
    Samples of input ``t`` are returned under its name with shape ``(..., size_t)``, the input flattened.

    Example
    -------
    >>> import numpy as np
    >>> from mojolearn import bayes, ops
    >>> y = np.array([0.3, -0.2, 1.1, 0.4], np.float32)
    >>> with ops.Session() as s:
    ...     mu = s.tensor(np.zeros(1, np.float32))
    ...     r = s.sub(s.tensor(y), mu)
    ...     logp = s.scale(s.sum(s.mul(r, r)), -0.5)
    ...     s.capture(inputs=[mu], outputs=[logp]).save("normal_mean.mlp")
    >>> mcmc = bayes.MCMC(bayes.NUTS(bayes.UserModel("normal_mean.mlp", param_names=["mu"])),
    ...                   num_warmup=200, num_samples=500, num_chains=4)
    >>> mcmc.run(0)
    >>> mcmc.get_samples()["mu"].shape
    (2000, 1)
    """
    _kind = _MODEL_USER

    def __init__(self, program, *, param_names=None):
        self.program = program
        self.param_names = param_names
