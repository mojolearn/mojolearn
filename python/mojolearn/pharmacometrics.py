# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes: the public home of the pharmacometrics work (lane pkpd-unify-1). It holds no code of its
# own and loads no binding at import (lane post090-verify-split-1, 2026-12-01): each public name lives in the
# private module of its native family and is imported on first touch (`_LAZY`): the estimator and NM-TRAN
# reader in `_pmx_estimator` and the diagnostics in `_pmx_diagnostics` (nlme), the simulator and the matrix
# exponentials in `_pmx_numerics` (pkpd). The notes on the diagnostics' native call are in _pmx_diagnostics.py.
"""Pharmacometrics: population models, dosing simulation and their diagnostics.

:class:`NonlinearMixedEffects` estimates a population model from NONMEM-style records (FO, FOCE, FOCEI,
Laplace, SAEM); :func:`read_nmtran` reads a NONMEM control stream into its specification and
``NonlinearMixedEffects.from_nmtran`` builds the estimator from one. :func:`simulate` runs NONMEM-style dosing records through a structural model: the closed-form
one-, two- and three-compartment models, any linear compartment system (matrix exponential), or an ODE model
of the right-hand-side catalogue (Michaelis-Menten, indirect response, target-mediated binding, transit
chains, zero-order input) integrated by Dormand-Prince 5(4) (``'RK45'``) or variable-order BDF (``'BDF'``).
:func:`expm` and :func:`expm_multiply` are the matrix exponentials those models use (also in
:mod:`mojolearn.linalg`).

:func:`vpc` computes a visual predictive check and :func:`npde` the normalised prediction distribution
errors with their summary tests. Both take arrays: the observations in NONMEM's long layout (one row per
observation) and the simulated replicates as the rows of a matrix, for example the output of
``NonlinearMixedEffects.simulate(..., n_replicates=K)`` at the observation records. They return arrays:
plotting is left to the caller. In ``identical`` mode, Mojolearn returns the same bits on Apple, NVIDIA and
AMD GPUs.

Examples
--------
>>> import numpy as np, mojolearn
>>> from mojolearn import pharmacometrics as pmx
>>> rng = np.random.default_rng(0)
>>> t = np.tile(np.arange(1, 9, dtype=np.float32), 10)
>>> sim = rng.normal(size=(50, t.size)).astype(np.float32)
>>> pmx.vpc(t, sim[0], sim[1:], bins=4)["obs_quantiles"].shape
(1, 4, 3)
"""

# lane pkpd-unify-1 (2026-11-29): the one public home of the pharmacometrics work. The estimator
# (`_pmx_estimator`, the nlme family's binding) and the simulator with the matrix exponentials
# (`_pmx_numerics`, the pkpd family's binding) stay in their own private modules, so each native family
# keeps its own files (bindings/release_families.json) and a module is imported, and its binding connected,
# when one of its names is first touched: once per process, never on a call.
_LAZY = {
    # lane post090-verify-split-1 (2026-12-01): vpc and npde too, so this module loads no binding at its import
    # and `simulate` (pkpd) does not load the nlme family's `_mojolearn_x_pmx_host`
    "vpc": "._pmx_diagnostics",
    "npde": "._pmx_diagnostics",
    "NonlinearMixedEffects": "._pmx_estimator",
    "read_nmtran": "._pmx_estimator",  # lane nmtran-1: NM-TRAN control streams, the estimator's binding
    "simulate": "._pmx_numerics",
    "expm": "._pmx_numerics",
    "expm_multiply": "._pmx_numerics",
}


def __getattr__(name):
    # glue: import-time resolution of a lazy public name, once (the value is bound in this module)
    where = _LAZY.get(name)
    if where is None:
        raise AttributeError(f"module 'mojolearn.pharmacometrics' has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(where, __package__), name)
    globals()[name] = value
    return value


__all__ = ["NonlinearMixedEffects", "simulate", "vpc", "npde", "expm", "expm_multiply", "read_nmtran"]
