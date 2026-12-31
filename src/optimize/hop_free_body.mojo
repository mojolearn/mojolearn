# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""basinhopping's local searches by COBYLA and COBYQA (lane w787): one search from the walk's point, in the walk's own
thread or task, by minimize's own bodies (optimize/cobyla_body.mojo, cobyqa_body.mojo) over the request block of
optimize/free_fn_run.mojo `free_hop_request`. A walk is a chain, so its searches' first interpolation points are formed
here, one after another, where minimize's many starts have a launch for them. No allocation, no module state."""
from checks.numerics import _nd_div, _nd_sub
from optimize.asked_rules import AskedPrograms
from optimize.cobyla_body import cobyla_solve
from optimize.cobyqa_body import cobyqa_solve
from optimize.free_body import (
    FI_FUN, FI_MAXCV, FI_NFEV, FI_STATUS, FQ_FREE, FQ_HELD, FQ_HI, FQ_LEN, FQ_LO, FQ_N, FQ_POINTS, FQ_SHIFT, FS_CTOL,
    free_eval, free_point, free_row,
)
from optimize.linalg_body import PF, PI, opt_clamp


@always_inline
def hop_free_scratch(n: Int, nf: Int, points: Int, per: Int) -> Int:
    """The start, the first points' values, the answer, and the solve's own words."""
    return nf + points + free_row(n) + per


@no_inline
def hop_free_search[COBYLA: Bool](x: PF, g: PF, a: PF, q: PI, ws: PF) -> Bool:
    """One local search from x (in place) by COBYLA, or by COBYQA; whether it succeeded. Its value, its evaluations and
    0, for its gradients, are left in the first three words of ws. a, q: the request block (no programs of constraints:
    1 word a point). g is 0: no gradient is formed. (Not inlined: a walk has two places that search, and a kernel would
    hold the whole method twice; one call a search is nothing beside it. Pointers alone cross the call: AGENTS.md part 6
    on called functions in NVIDIA kernels.)"""
    var n = Int(q[unsafe_offset=FQ_N])
    var nf = Int(q[unsafe_offset=FQ_FREE])
    var points = Int(q[unsafe_offset=FQ_POINTS])
    var z = ws
    var first = z.unsafe_offset(nf)
    var answer = first.unsafe_offset(points)
    var own = answer.unsafe_offset(free_row(n))
    var shift = a.unsafe_offset(Int(q[unsafe_offset=FQ_SHIFT]))
    for j in range(n):  # small-loop(over the variables)
        g[unsafe_offset=j] = Float32(0)
    if nf == 0:  # every variable is held by its bounds: the one point there is
        for j in range(n):  # small-loop(over the variables)
            x[unsafe_offset=j] = a[unsafe_offset=Int(q[unsafe_offset=FQ_HELD]) + j]
        var held = free_eval(0, z, a, q, first, own)
        ws[unsafe_offset=0] = held
        ws[unsafe_offset=1] = Float32(1)
        ws[unsafe_offset=2] = Float32(0)
        return True
    for k in range(nf):  # small-loop(over the free variables)
        var v = _nd_div(_nd_sub(x[unsafe_offset=Int(q[unsafe_offset=FQ_LEN + k])], shift[unsafe_offset=k]), shift[unsafe_offset=nf + k])
        z[unsafe_offset=k] = opt_clamp(v, a[unsafe_offset=Int(q[unsafe_offset=FQ_LO]) + k], a[unsafe_offset=Int(q[unsafe_offset=FQ_HI]) + k])
    for k in range(points):  # small-loop(over the first points: n + 1 or 2 n + 1)
        free_point(0, k, z, a, q, first.unsafe_offset(k), own)
    comptime if COBYLA:
        cobyla_solve(0, z, first, a, q, answer, own, AskedPrograms(), own)
    else:
        cobyqa_solve(0, z, first, a, q, answer, own, AskedPrograms(), own)
    for j in range(n):  # small-loop(over the variables)
        x[unsafe_offset=j] = answer[unsafe_offset=j]
    var status = Int(answer[unsafe_offset=n + FI_STATUS])  # 0 the last radius, 1 the target: both methods' successes
    var ok = (status == 0 or status == 1) and answer[unsafe_offset=n + FI_MAXCV] <= a[unsafe_offset=FS_CTOL]
    var value = answer[unsafe_offset=n + FI_FUN]
    var evaluations = answer[unsafe_offset=n + FI_NFEV]
    ws[unsafe_offset=0] = value
    ws[unsafe_offset=1] = evaluations
    ws[unsafe_offset=2] = Float32(0)
    return ok
