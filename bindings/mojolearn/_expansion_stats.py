# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STATISTICS LANE'S DOOR (lane stats-kit-2, 2026-11-29).

Owned by the `stats` expansion lane (`host_surface.EXPANSION_LANES`, fragment `_surface_stats.py`). The names are
defined in `_stats.py`, every function one call of the family's entry (`_stats_door.py`). This door imports nothing
at its top: a name is resolved by importing its module at its first read (`__getattr__`) and is then kept here, as
`_expansion_survival` does. Until lane stats-kit-2 these names were `_expansion_prep`'s.
"""
__all__ = ["mannwhitneyu", "ranksums", "wilcoxon", "ttest_ind", "ttest_rel", "ttest_1samp",
           "false_discovery_control", "multipletests",
           "PermutationMethod", "MonteCarloMethod"]  # lane stats-resample-1: the tests' resampling methods

#: name -> the module that defines it
_EXPORTS = dict.fromkeys(("mannwhitneyu", "ranksums", "wilcoxon", "ttest_ind", "ttest_rel", "ttest_1samp",
                          "false_discovery_control", "multipletests", "MannwhitneyuResult", "RanksumsResult",
                          "WilcoxonResult", "TtestResult", "ConfidenceInterval",
                          "PermutationMethod", "MonteCarloMethod"), "_stats")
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
