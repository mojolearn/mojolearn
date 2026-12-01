"""THE CAUSAL LANE'S DOOR (lane nf-causal, 2026-12-01).

Owned by the `causal` expansion lane (`host_surface.EXPANSION_LANES`, fragment `_surface_causal.py`). Every name is
defined in `causal.py` (mojolearn.causal) and reached through the family's one entry (`_causal_door.py`). This door
imports nothing at its top: a name is resolved by importing `causal` at its first read and is then kept here.
"""
__all__ = ["LogisticRegressionPropensityModel", "compute_propensity_score", "trim_propensity",
           "overlap_diagnostics", "OverlapResult", "IPWEstimator", "DRLearner", "NearestNeighborMatch", "SLearner",
           "TLearner", "XLearner", "uplift_curve", "qini_curve", "perfect_uplift_curve", "perfect_qini_curve",
           "uplift_auc_score", "qini_auc_score"]

#: name -> the module that defines it (a literal tuple: tools/public_runtime_inventory.py _export_table reads it)
_EXPORTS = dict.fromkeys((
    "LogisticRegressionPropensityModel", "compute_propensity_score", "trim_propensity", "overlap_diagnostics",
    "OverlapResult", "IPWEstimator", "DRLearner", "NearestNeighborMatch", "SLearner", "TLearner", "XLearner",
    "uplift_curve", "qini_curve", "perfect_uplift_curve", "perfect_qini_curve", "uplift_auc_score",
    "qini_auc_score",
), "causal")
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
