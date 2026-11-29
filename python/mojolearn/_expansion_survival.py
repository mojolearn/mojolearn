# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SURVIVAL LANE'S DOOR (lane survival-2, 2026-11-29).

Owned by the `survival` expansion lane (`host_surface.EXPANSION_LANES`, fragment `_surface_survival.py`). The names
are defined in the module of the operation they call (`_survival.py`: Kaplan-Meier and the log-rank tests;
`_survival_cox.py`: the Cox model; `_survival_metrics.py`: the survival metrics), all through the family's one
entry (`_survival_door.py`). This door imports none of them at its top: a name is resolved by importing its one
module at its first read (`__getattr__`) and is then kept here, as `_expansion_prep` does.
"""
__all__ = ["KaplanMeierFitter", "logrank_test", "multivariate_logrank_test", "CoxPHFitter",
           "concordance_index", "concordance_index_censored", "concordance_index_ipcw", "cumulative_dynamic_auc",
           "brier_score", "integrated_brier_score"]

#: name -> the module that defines it
_EXPORTS = {
    **dict.fromkeys(("KaplanMeierFitter", "StatisticalResult", "logrank_test", "multivariate_logrank_test"),
                    "_survival"),
    "CoxPHFitter": "_survival_cox",
    **dict.fromkeys(("concordance_index", "concordance_index_censored", "concordance_index_ipcw",
                     "cumulative_dynamic_auc", "brier_score", "integrated_brier_score"), "_survival_metrics"),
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
