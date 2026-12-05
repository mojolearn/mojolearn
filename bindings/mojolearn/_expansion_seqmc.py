# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SEQUENTIAL-MODELS LANE'S DOOR (lane nf-particle-hmm, 2026-12-01).

Owned by the `seqmc` expansion lane (`host_surface.EXPANSION_LANES`, fragment `_surface_seqmc.py`). The names are
defined in the module of the operation they call (`_seqmc_hmm.py`: the hidden Markov models; `_seqmc_pf.py`: the
particle filters and their models), all through the family's one entry (`_seqmc_door.py`). This door imports none
of them at its top: a name is resolved by importing its one module at its first read (`__getattr__`) and is then
kept here, as `_expansion_survival` does.
"""
__all__ = ["CategoricalHMM", "GaussianHMM", "ParticleFilter", "LinearGauss", "MVLinearGauss", "StochVol",
           "BearingsOnly"]

#: name -> the module that defines it
_EXPORTS = {
    **dict.fromkeys(("CategoricalHMM", "GaussianHMM", "ConvergenceMonitor"), "_seqmc_hmm"),
    **dict.fromkeys(("ParticleFilter", "LinearGauss", "MVLinearGauss", "StochVol", "BearingsOnly"), "_seqmc_pf"),
}
_DIR = frozenset(_EXPORTS) | {"__all__", "__builtins__", "__cached__", "__doc__", "__file__", "__loader__",
                              "__name__", "__package__", "__spec__", "_EXPORTS", "_DIR"}


def __getattr__(name):
    # glue: once per name, at its first read: import the one module that defines it
    where = _EXPORTS.get(name)
    if where is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(f"{__package__}.{where}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(_DIR)  # glue: module attribute names for dir
