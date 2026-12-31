# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/guards_gathered.mojo IN A SPLIT BUILD (audit w1185a, 2026-12-30; staged over it by tools/ops/capi_split.py):
the front asserts no family's experiment-define refusals. Each unit root asserts its own families' constants
(tools/experiment_guards.py `roots`: every core/experiment_guards_<family>.mojo is asserted by at least one unit
root), and a define is a flag of the whole column, passed to every library of it, so the family's own units refuse a
removed or illegal define when they are compiled with it. The front imports no family's guard module, so a family's
new refusal moves that family's units' keys and not the front's. The shared refusals
(core/six_lane_experiment_guards.mojo) are still asserted by the C root itself. Imports nothing."""

#: True: the families' refusals are their own units' (module note)
comptime FAMILY_GUARDS_OK = True
