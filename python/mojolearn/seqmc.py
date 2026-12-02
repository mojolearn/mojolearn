# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Sequential models: hidden Markov models and particle filters.

`CategoricalHMM` and `GaussianHMM` take hmmlearn's names and parameters: Baum-Welch fitting, the forward-backward
posteriors, Viterbi and posterior decoding, for many sequences at once. `ParticleFilter` runs bootstrap and
auxiliary particle filters with systematic or stratified resampling on the built-in state-space models
`LinearGauss`, `MVLinearGauss`, `StochVol` and `BearingsOnly` (the names and parameters of the `particles`
library), or on `UserStateSpace`, whose transition and observation are your own saved programs, for many
independent filters at once.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. That holds for the particle
filters too: every random draw is a pure function of the seed, the filter and the draw's position, and the
resampling picks its particles from a fixed-order prefix sum, so every device keeps the same particles.

Every class takes ``device=None | "gpu" | "cpu"``: None runs on this installation's device, "cpu" on the CPU,
"gpu" requires a GPU installation.

Examples
--------
>>> import numpy as np
>>> from mojolearn import seqmc
>>> X = np.array([[0.1], [0.3], [5.2], [4.9], [0.2], [5.1]], dtype=np.float32)
>>> hmm = seqmc.GaussianHMM(n_components=2, n_iter=5).fit(X)
>>> states = hmm.predict(X)
"""
from ._seqmc_hmm import CategoricalHMM, GaussianHMM, ConvergenceMonitor
from ._seqmc_pf import ParticleFilter, LinearGauss, MVLinearGauss, StochVol, BearingsOnly, UserStateSpace

__all__ = ["CategoricalHMM", "GaussianHMM", "ConvergenceMonitor", "ParticleFilter", "LinearGauss", "MVLinearGauss",
           "StochVol", "BearingsOnly", "UserStateSpace"]
