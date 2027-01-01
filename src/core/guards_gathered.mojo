# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EVERY FAMILY'S EXPERIMENT-DEFINE REFUSALS, FOR THE C ROOT (audit w1185a, 2026-12-30), IN THE SINGLE LIBRARY: the
constants of core/experiment_guards_<family>.mojo as one, which capi/mojolearn_core_capi.mojo asserts in its
handshake, so the one library refuses a removed or illegal define whatever family it belonged to (lane
lost-mechanisms, 2026-12-09; tools/experiment_guards.py `roots`).

WHY ONE FILE. The C root imported each family's module itself, so one family's new refusal moved the front's build
key, and with it every verify test's verdict, though the front compiles none of that family's code. A SPLIT BUILD
stages capi/split/front/core/guards_gathered.mojo over this file: there every unit root asserts its own families'
constants (each family module is asserted by at least one unit root, and a define is passed to every library of a
column, so the family's own units refuse it), and the front asserts none: a family's new refusal rebuilds that
family's units alone. The shared refusals (core/six_lane_experiment_guards.mojo) are asserted by every root itself, as
before.

A NEW FAMILY MODULE is added to the two lists below; tools/experiment_guards.py `roots` fails while one is missing."""
from core.experiment_guards_base import BASE_GUARDS_OK
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
from core.experiment_guards_decomposition import DECOMPOSITION_GUARDS_OK
from core.experiment_guards_kernel import KERNEL_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from core.experiment_guards_metrics import METRICS_GUARDS_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK
from core.experiment_guards_prep import PREP_GUARDS_OK
from core.experiment_guards_series import SERIES_GUARDS_OK
from core.experiment_guards_trees import TREES_GUARDS_OK

#: True when every family's refusals hold (each constant's own `comptime assert` says which define it refuses)
comptime FAMILY_GUARDS_OK = (BASE_GUARDS_OK and CLUSTER_GUARDS_OK and DECOMPOSITION_GUARDS_OK and KERNEL_GUARDS_OK
                             and LINEAR_GUARDS_OK and NEURAL_GUARDS_OK and SERIES_GUARDS_OK and TREES_GUARDS_OK
                             and METRICS_GUARDS_OK and PREP_GUARDS_OK)
