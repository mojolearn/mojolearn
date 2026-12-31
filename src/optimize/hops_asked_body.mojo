# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE RUN OF A WALK WHOSE FUNCTION CALLS THE LIBRARY, a start a unit (lane w1264, 2026-12-31): optimize/hops_body.mojo's two bodies by
the asking instance HOP_ASKED (its note), for basinhopping and dual_annealing. `q` begins with the AK_* words of optimize/asked_cells.mojo,
the walk's HQ_* behind them; `s` with the walks' rows (`hop_row`), then the heads, the states and the tapes. The rounds:
optimize/asked_walk.mojo. No launch, no allocation, no state."""
from optimize.asked_cells import AK_LEN, asked_programs, asked_run_ends
from optimize.asked_rules import ASKED_OBJECTIVE
from optimize.hops_body import HOP_ASKED, anneal_walk, hop_walk
from optimize.linalg_body import PF, PI


@always_inline
def hop_asked_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Start t of basinhopping."""
    var p = asked_programs(q, t)
    p.begin(s)
    hop_walk[HOP_ASKED](t, a, q.unsafe_offset(AK_LEN), s, ws, p.tape_of(s, ASKED_OBJECTIVE), p.state_of(s, ASKED_OBJECTIVE))
    asked_run_ends(q, s, t, p)


@always_inline
def anneal_asked_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Start t of dual_annealing."""
    var p = asked_programs(q, t)
    p.begin(s)
    anneal_walk[HOP_ASKED](t, a, q.unsafe_offset(AK_LEN), s, ws, p.tape_of(s, ASKED_OBJECTIVE), p.state_of(s, ASKED_OBJECTIVE))
    asked_run_ends(q, s, t, p)
