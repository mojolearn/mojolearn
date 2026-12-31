# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CALLER'S PROGRAMS inside a launch of variational inference (usermodel/eval.mojo): one particle, or one sample, a thread.
A program's inputs are filled from up to three places of the call's words, one behind another: a particle's sites, then the
data that every particle reads where they lie, then its own noise. Which programs run here and which are replayed by a
session is decided when the model is made (vi/packed.mojo).

`scr`: the thread's own words, two of every scratch word of the largest program (values, then adjoints); four of them and
six vectors for a column of the Hessian. No allocation, no state."""
from bayes.common import F32P, add, div, mul, sub
from core.step_run import StepInts
from usermodel.eval import (
    um_backward, um_forward, um_header, um_hessian_product, um_ref,
)
from usermodel.words import UH_D, UH_NIN, UH_OUT, UH_OUTN, UH_SLOTS, uh_in_size, uh_in_slot
from vi.sites import site_bend, site_pull, site_push
from vi.words import (
    IP, LAW_NONE, SI_LAW, SI_LEN, SI_NU, SI_SUPPORT, SI_U, SI_X, VN_SCALE, VO_ARGS, VO_BATCH, VO_BOUNDS, VO_C, VO_EPS, VO_GA, VO_GIVEN,
    VO_GP, VO_GU, VO_GX, VO_H, VO_LQ, VO_LQG, VO_NUM, VO_OUT, VO_PRIOR_SCALE, VO_R1G, VO_R1V, VO_R2G, VO_R2V, VO_U, VO_XS, VS_D,
    VS_HAS_PRIOR, VS_K, VS_LEN, VS_M, VS_NA, VS_NE, VS_NOISE, VS_P, VS_PLAN, VS_PLAN_DENSITY, VS_PLAN_DRAW, VS_PLAN_PREDICT,
    VS_PLAN_PRIOR, VS_X, vs,
)


@always_inline
def _load(plan: F32P, scr: F32P, a: F32P, na: Int, b: F32P, nb: Int, c: F32P):
    """The program's inputs: na words of `a`, nb of `b`, the others of `c`."""
    var at = 0
    for k in range(um_header(plan, UH_NIN)):  # the program's inputs
        var slot = um_header(plan, uh_in_slot(k))
        for e in range(um_header(plan, uh_in_size(k))):  # the input's words
            var v: Float32
            if at < na:
                v = a[unsafe_offset=at]
            elif at < na + nb:
                v = b[unsafe_offset=at - na]
            else:
                v = c[unsafe_offset=at - na - nb]
            scr[unsafe_offset=slot + e] = v
            at += 1


@always_inline
def _unswept(plan: F32P, scr: F32P) -> F32P:
    """The adjoints, all zero."""
    var slots = um_header(plan, UH_SLOTS)
    var adj = scr.unsafe_offset(slots)
    for e in range(slots):  # every adjoint starts at zero
        adj[unsafe_offset=e] = Float32(0)
    return adj


@always_inline
def _gathered(plan: F32P, adj: F32P, first: Int, count: Int, dst: F32P):
    """The adjoints of the inputs' words first .. first + count - 1, one input behind another."""
    var at = 0
    for k in range(um_header(plan, UH_NIN)):  # the program's inputs
        var slot = um_header(plan, uh_in_slot(k))
        for e in range(um_header(plan, uh_in_size(k))):  # the input's words
            if at >= first and at < first + count:
                dst[unsafe_offset=at - first] = adj[unsafe_offset=slot + e]
            at += 1


@always_inline
def _slope(plan: F32P, scr: F32P) -> Float32:
    """The program's one value at the inputs loaded, its adjoints swept back from it."""
    um_forward(plan, scr)
    var at = um_header(plan, UH_OUT)
    var v = um_ref(plan, scr, at)[unsafe_offset=0]
    var adj = _unswept(plan, scr)
    if at >= 0:
        adj[unsafe_offset=at] = Float32(1)
        um_backward(plan, scr)
    return v


@always_inline
def value_cell(s: Int, q: StepInts, spec: IP, plan: F32P, w: F32P, scr: F32P):
    """ST_VALUE. Particle s: the log density's program at its x and the data, and the prior's at its x; a0: the gradient in the
    data is wanted too."""
    var nx = vs(spec, VS_X)
    var na = vs(spec, VS_NA)
    var x = w.unsafe_offset(vs(spec, VO_XS) + s * nx)
    var data = w.unsafe_offset(vs(spec, VO_BATCH))
    var own = plan.unsafe_offset(vs(spec, VS_PLAN))
    _load(own, scr, x, nx, data, na, data)
    w[unsafe_offset=vs(spec, VO_R1V) + s] = _slope(own, scr)
    var adj = scr.unsafe_offset(um_header(own, UH_SLOTS))
    _gathered(own, adj, 0, nx, w.unsafe_offset(vs(spec, VO_R1G) + s * nx))
    if q.a0 != 0:
        _gathered(own, adj, nx, na, w.unsafe_offset(vs(spec, VO_GA) + s * na))
    if vs(spec, VS_HAS_PRIOR) == 0:
        return
    var prior = plan.unsafe_offset(vs(spec, VS_PLAN_PRIOR))
    _load(prior, scr, x, nx, x, 0, x)
    w[unsafe_offset=vs(spec, VO_R2V) + s] = _slope(prior, scr)
    _gathered(prior, scr.unsafe_offset(um_header(prior, UH_SLOTS)), 0, nx, w.unsafe_offset(vs(spec, VO_R2G) + s * nx))


@always_inline
def draw_cell(s: Int, spec: IP, plan: F32P, w: F32P, scr: F32P):
    """ST_DRAW. Particle s of the caller's guide: x out of the parameters and its noise."""
    var ne = vs(spec, VS_NE)
    var nx = vs(spec, VS_X)
    var own = plan.unsafe_offset(vs(spec, VS_PLAN_DRAW))
    var noise = w.unsafe_offset(vs(spec, VO_EPS) + s * ne)
    _load(own, scr, w.unsafe_offset(vs(spec, VO_C)), vs(spec, VS_P), noise, ne, noise)
    um_forward(own, scr)
    var made = um_ref(own, scr, um_header(own, UH_OUT))
    for e in range(nx):  # the sites' numbers
        w[unsafe_offset=vs(spec, VO_XS) + s * nx + e] = made[unsafe_offset=e]


@always_inline
def density_cell(s: Int, spec: IP, plan: F32P, w: F32P, scr: F32P):
    """ST_DENSITY. log q of particle s, and its gradient in the parameters and in x."""
    var nx = vs(spec, VS_X)
    var np = vs(spec, VS_P)
    var own = plan.unsafe_offset(vs(spec, VS_PLAN_DENSITY))
    var x = w.unsafe_offset(vs(spec, VO_XS) + s * nx)
    _load(own, scr, w.unsafe_offset(vs(spec, VO_C)), np, x, nx, x)
    w[unsafe_offset=vs(spec, VO_LQ) + s] = _slope(own, scr)
    _gathered(own, scr.unsafe_offset(um_header(own, UH_SLOTS)), 0, np + nx, w.unsafe_offset(vs(spec, VO_LQG) + s * (np + nx)))


@always_inline
def pull_cell(s: Int, spec: IP, plan: F32P, w: F32P, scr: F32P):
    """ST_PULL. The gradient in the parameters of particle s's draw, seeded with its cotangent (VO_GU)."""
    var ne = vs(spec, VS_NE)
    var nx = vs(spec, VS_X)
    var np = vs(spec, VS_P)
    var own = plan.unsafe_offset(vs(spec, VS_PLAN_DRAW))
    var noise = w.unsafe_offset(vs(spec, VO_EPS) + s * ne)
    _load(own, scr, w.unsafe_offset(vs(spec, VO_C)), np, noise, ne, noise)
    um_forward(own, scr)
    var adj = _unswept(own, scr)
    var at = um_header(own, UH_OUT)
    if at >= 0:
        for e in range(nx):  # the draw's numbers
            adj[unsafe_offset=at + e] = w[unsafe_offset=vs(spec, VO_GU) + s * nx + e]
        um_backward(own, scr)
    _gathered(own, adj, 0, np, w.unsafe_offset(vs(spec, VO_GP) + s * np))


@always_inline
def predict_cell(s: Int, spec: IP, plan: F32P, w: F32P, scr: F32P):
    """ST_PREDICT. The predictive program at sample s, the data and the sample's noise."""
    var nx = vs(spec, VS_X)
    var noise = vs(spec, VS_NOISE)
    var m = vs(spec, VS_M)
    var own = plan.unsafe_offset(vs(spec, VS_PLAN_PREDICT))
    _load(own, scr, w.unsafe_offset(vs(spec, VO_XS) + s * nx), nx, w.unsafe_offset(vs(spec, VO_ARGS)), vs(spec, VS_NA),
          w.unsafe_offset(vs(spec, VO_EPS) + s * noise))
    um_forward(own, scr)
    var made = um_ref(own, scr, um_header(own, UH_OUT))
    for e in range(m):  # the program's answers
        w[unsafe_offset=vs(spec, VO_OUT) + s * m + e] = made[unsafe_offset=e]


@always_inline
def predict_pull_cell(s: Int, spec: IP, plan: F32P, w: F32P, scr: F32P):
    """ST_PREDICT_PULL. The pull of the gradient given in its answers, in the sample and in the data."""
    var nx = vs(spec, VS_X)
    var na = vs(spec, VS_NA)
    var noise = vs(spec, VS_NOISE)
    var m = vs(spec, VS_M)
    var own = plan.unsafe_offset(vs(spec, VS_PLAN_PREDICT))
    _load(own, scr, w.unsafe_offset(vs(spec, VO_XS) + s * nx), nx, w.unsafe_offset(vs(spec, VO_ARGS)), na,
          w.unsafe_offset(vs(spec, VO_EPS) + s * noise))
    um_forward(own, scr)
    var adj = _unswept(own, scr)
    var at = um_header(own, UH_OUT)
    if at >= 0:
        for e in range(m):  # the program's answers
            adj[unsafe_offset=at + e] = w[unsafe_offset=vs(spec, VO_GIVEN) + s * m + e]
        um_backward(own, scr)
    _gathered(own, adj, 0, nx, w.unsafe_offset(vs(spec, VO_GX) + s * nx))
    _gathered(own, adj, nx, na, w.unsafe_offset(vs(spec, VO_GA) + s * na))


@always_inline
def _curved(own: F32P, w: F32P, scr: F32P, x: F32P, nx: Int, data: F32P, na: Int, along: F32P, answer: F32P):
    """answer = (the Hessian of the program at x and the data) along, both of all its inputs."""
    var slots = um_header(own, UH_SLOTS)
    _load(own, scr, x, nx, data, na, data)
    _ = _slope(own, scr)
    um_hessian_product(own, scr, scr.unsafe_offset(2 * slots), along, answer)


@always_inline
def hessian_cell(j: Int, spec: IP, plan: F32P, w: F32P, scr: F32P):
    """ST_HESSIAN. Column j of minus the Hessian of the log joint in u at the mode (particle 0): with v = e_j and dx = J v,
    J' (H_x dx) + (dJ v)' g_x + the curvature of log |J| and of a declared prior."""
    var nk = vs(spec, VS_K)
    var nd = vs(spec, VS_D)
    var nx = vs(spec, VS_X)
    var na = vs(spec, VS_NA)
    var whole = nx + na
    var v = scr
    var dx = v.unsafe_offset(nd)
    var bent = dx.unsafe_offset(whole)
    var total = bent.unsafe_offset(whole)
    var column = total.unsafe_offset(nx)
    var own_words = column.unsafe_offset(nd)
    var x = w.unsafe_offset(vs(spec, VO_XS))
    var u = w.unsafe_offset(vs(spec, VO_U))
    var gx = w.unsafe_offset(vs(spec, VO_GX))
    var data = w.unsafe_offset(vs(spec, VO_BATCH))
    for i in range(nd):  # the direction
        v[unsafe_offset=i] = Float32(1) if i == j else Float32(0)
    for e in range(whole):  # (the data are held)
        dx[unsafe_offset=e] = Float32(0)
    for k in range(nk):  # the sites
        var row = spec.unsafe_offset(VS_LEN + k * SI_LEN)
        var at_u = vs(row, SI_U)
        var at_x = vs(row, SI_X)
        site_push(vs(row, SI_SUPPORT), vs(row, SI_NU), w[unsafe_offset=vs(spec, VO_BOUNDS) + 2 * k],
                  w[unsafe_offset=vs(spec, VO_BOUNDS) + 2 * k + 1], u.unsafe_offset(at_u), x.unsafe_offset(at_x), v.unsafe_offset(at_u),
                  dx.unsafe_offset(at_x))
    _curved(plan.unsafe_offset(vs(spec, VS_PLAN)), w, own_words, x, nx, data, na, dx, bent)
    var scale = w[unsafe_offset=vs(spec, VO_NUM) + VN_SCALE]
    for e in range(nx):  # the sites' numbers
        total[unsafe_offset=e] = mul(scale, bent[unsafe_offset=e])
    if vs(spec, VS_HAS_PRIOR) != 0:
        _curved(plan.unsafe_offset(vs(spec, VS_PLAN_PRIOR)), w, own_words, x, nx, x, 0, dx, bent)
        for e in range(nx):  # the sites' numbers
            total[unsafe_offset=e] = add(total[unsafe_offset=e], bent[unsafe_offset=e])
    for k in range(nk):  # the sites
        var row = spec.unsafe_offset(VS_LEN + k * SI_LEN)
        var at_u = vs(row, SI_U)
        var at_x = vs(row, SI_X)
        var nu = vs(row, SI_NU)
        var support = vs(row, SI_SUPPORT)
        var lower = w[unsafe_offset=vs(spec, VO_BOUNDS) + 2 * k]
        var upper = w[unsafe_offset=vs(spec, VO_BOUNDS) + 2 * k + 1]
        var free = vs(row, SI_LAW) == LAW_NONE
        site_pull(support, nu, lower, upper, u.unsafe_offset(at_u), x.unsafe_offset(at_x), total.unsafe_offset(at_x),
                  column.unsafe_offset(at_u), False)
        site_bend(support, nu, lower, upper, u.unsafe_offset(at_u), x.unsafe_offset(at_x), gx.unsafe_offset(at_x), v.unsafe_offset(at_u),
                  dx.unsafe_offset(at_x), column.unsafe_offset(at_u), free)
        for i in range(at_u, at_u + nu):  # the site's numbers
            var h = column[unsafe_offset=i]
            if not free:
                var spread = w[unsafe_offset=vs(spec, VO_PRIOR_SCALE) + i]
                h = sub(h, div(v[unsafe_offset=i], mul(spread, spread)))
            w[unsafe_offset=vs(spec, VO_H) + i * nd + j] = sub(Float32(0), h)
