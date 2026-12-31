# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""COBYLA and COBYQA where the objective or a constraint's program calls the library (lane w1254, 2026-12-31): one run of
start t's solve as one unit (optimize/asked_cells.mojo; the rounds: optimize/asked_search.mojo), by the bodies every other
caller runs. The first interpolation points, a launch of their own where the programs run in the kernel
(optimize/free_body.mojo `free_point_unit`), are asked here one after another, before the first iteration is saved: n + 1
of them, or 2 n + 1, the most a round asks again."""
from optimize.asked_cells import AK_LEN, asked_programs, asked_run_ends
from optimize.cobyla_body import cobyla_solve
from optimize.cobyqa_body import cobyqa_solve
from optimize.free_body import (
    FQ_EQ_COUNT, FQ_FREE, FQ_IQ_COUNT, FQ_N, FQ_POINTS, FQ_VALUES, FQ_X0, free_eval_asked, free_first, free_row,
)
from optimize.linalg_body import PF, PI


@always_inline
def free_asked_unit[COBYLA: Bool](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Behind the AK_* words `q` holds the FQ_* ones; the answers in `s` are free_body.mojo's (a row a start, then the first
    points' values)."""
    var own = q.unsafe_offset(AK_LEN)
    var nf = Int(own[unsafe_offset=FQ_FREE])
    var points = Int(own[unsafe_offset=FQ_POINTS])
    var row = 1 + Int(own[unsafe_offset=FQ_IQ_COUNT]) + Int(own[unsafe_offset=FQ_EQ_COUNT])
    var first = s.unsafe_offset(Int(own[unsafe_offset=FQ_VALUES]) + t * points * row)
    var x0 = a.unsafe_offset(Int(own[unsafe_offset=FQ_X0]) + t * nf)
    var p = asked_programs(q, t)
    p.begin(s)
    var ready = True
    if not p.resumes(s):
        for k in range(points):  # small-loop(over the first points)
            free_first(k, x0, a, own, ws)
            var dst = first.unsafe_offset(k * row)
            dst[unsafe_offset=0] = free_eval_asked(t, ws, a, own, dst.unsafe_offset(1), ws.unsafe_offset(nf), p, s)
            if p.ended(s):
                ready = False
                break
    if ready and nf > 0:  # (no free variable: the one point there is, which the host reads)
        var dst = s.unsafe_offset(t * free_row(Int(own[unsafe_offset=FQ_N])))
        comptime if COBYLA:
            cobyla_solve[True](t, x0, first, a, own, dst, ws, p, s)
        else:
            cobyqa_solve[True](t, x0, first, a, own, dst, ws, p, s)
    asked_run_ends(q, s, t, p)
