# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TRANSPORT PROBLEM, ASKED OF THE OPTIMIZERS (audit w769, 2026-12-23). scipy.stats.wasserstein_distance_nd
(x_prep/stats_shares_entry.mojo `_distance_nd`) forms the costs and the shares in a prep program and has the linear program
solved by optimize/transport_lp.mojo `transport_optimum`, reached here ONCE PER CALL. The prep units imported the dual
simplex body itself and ran it as a unit of the program, so every library that holds the prep runners compiled the
optimizers' method a second time.

In the single library the function here is that call. A split build stages capi/split/front/optimize/seam_transport.mojo over
this file: the same name, one call of the optimize unit (capi/split/unit_optimize.mojo answers SEAM_TRANSPORT_LP), which holds
linprog's bodies already.

COST (Care): once per wasserstein_distance_nd call; every pivot is inside the callee. The costs, the shares and the answer
are the caller's host addresses. Ids: core/seam_ids_u3.mojo."""
from optimize.transport_lp import transport_optimum


@always_inline
def seam_transport_optimum(costs: Int, shares: Int, m: Int, n: Int, answer: Int) raises:
    """`transport_optimum` on the caller's words."""
    transport_optimum(costs, shares, m, n, answer)
