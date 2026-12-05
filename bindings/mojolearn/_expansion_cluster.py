# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CLUSTER LANE'S PUBLIC DOOR.

Owned by the `cluster` expansion lane. `mojolearn/__init__.py` imports this
module and makes every name in `__all__` public as `mojolearn.<name>`; a name
that is already public is refused at import. Put the classes here, or import
them here from the lane's own modules. Two optional hooks route a SAVED model
to the CPU (`mojolearn.host_model`); `_classical_host.py` merges them when it is
first imported, after the package, so both may rely on every module existing:

  CLASSICAL_HOST_BASENAMES     {"_mojolearn_x_cluster": "_mojolearn_x_cluster_host"}
  def classical_host_formats() -> {"mojolearn-<format>-1": {"Estimator": HostEstimator}}
                               import `_classical_host` INSIDE it and subclass
                               its `_HostBound`; never import it at module level

The classes are defined one module per algorithm
(`_cluster_minibatch_kmeans.py`, `_cluster_bisecting_kmeans.py`,
`_cluster_mean_shift.py`, `_cluster_optics.py`, `_cluster_affinity.py`,
`_cluster_bayesian_mixture.py`, `_cluster_harmony.py`) over the shared part
`_cluster_common.py`; this door loads every one of them once, at its import
(`_hub_parts.load`, the declared hub part load), and holds every name it held
when the classes were defined here, with the same identity. Each class's
`__module__` is the module that defines it; each module enters its class in
the family's fixed tables at its end (`_cluster_common._enter_cluster_class`),
and the family's binding and owner connections run in `_cluster_common.py`.
"""
from ._cluster_common import (  # noqa: F401 - the shared names this door always held
    _backend, _buffer, Array, NumericModeMixin, _native_family_bridge, _NATIVE, _NATIVE_CONTEXT,
    _E_NEAREST, _E_DISTANCES, _E_MINIBATCH, _E_BISECT, _E_BISECT_PREDICT, _E_MEANSHIFT, _E_OPTICS,
    _E_AFFINITY, _E_BGMM, _E_BGMM_SCORE, _E_MINIBATCH_PARTIAL, _XCluster, _CentersMixin,
    _connect_cluster_owner_context,
)

__all__ = ["MiniBatchKMeans", "BisectingKMeans", "MeanShift", "OPTICS", "AffinityPropagation", "BayesianGaussianMixture", "Harmony",
           "SelfOrganizingMap", "FlowSOM"]

# THE DECLARED HUB PART LOAD (bindings/mojolearn/_hub_parts.py): name -> the
# algorithm module that defines it, a literal, in the order the names were
# defined in this file before the classes moved to one module per algorithm.
# tools/lane_select.py charges a name a lane uses to its module, and nothing
# else of this table; tools/release_families.py check keeps every listed
# module's top level to definitions and its own table entries.
from . import _hub_parts  # noqa: E402
_hub_parts.load(__name__, {
    "MiniBatchKMeans": "_cluster_minibatch_kmeans", "BisectingKMeans": "_cluster_bisecting_kmeans",
    "MeanShift": "_cluster_mean_shift", "OPTICS": "_cluster_optics", "AffinityPropagation": "_cluster_affinity",
    "BayesianGaussianMixture": "_cluster_bayesian_mixture", "Harmony": "_cluster_harmony",
    "SelfOrganizingMap": "_cluster_flowsom", "FlowSOM": "_cluster_flowsom",
})
del _hub_parts
