# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A RUN OF THE OPTIMIZER BACKWARD, and the numbers of a replay that takes every particle at once.

A STEP maps the state (x, m, v) to (x', m', v') by its gradient g = dL/dx (x, y), y the data. With the gradients X, M, V in the three
of x', m', v' and l in the step's loss (c 0 where 'ClippedAdam' held g, else 1):
  Adam       A = M - X rate / D,  D = sqrt(v') / root + eps         B = V + X rate m' / (2 D^2 root sqrt(v'))
             t = c (A (1 - b1) + 2 B (1 - b2) g)                    into m: b1 A        into v: b2 B
  Momentum   A = M - step X,  t = A                                 into m: mass A
  SGD        t = - step X
  into x: X + (d^2 L / dx dx) t + l g                               into y: (d^2 L / dy dx) t + l dL/dy
L's second derivatives along t are the difference of its exact gradients at x + h t and x - h t over 2 h, both on the step's own draws and
rows: h t is 2^-6 of the largest number of x, at least of 1, at its largest (the Laplace approximation's step of a replayed model:
vi/scale_cells.mojo `nudge_cell`). A step that `stable_update` did not take hands its gradients on.

One function a launch, a unit's own words written by no other. No allocation, no state."""
from bayes.common import F32P, add, div, mul, qnan, sq, sub
from core.step_run import StepInts
from optimize.difference_reach import difference_reach_along
from vi.scale_cells import VI_APART
from vi.words import (
    FLAG_RUN, IP, OP_CLIPPED_ADAM, OP_MOMENTUM, OP_SGD, VN_B1, VN_B2, VN_CLIP, VN_EPS, VN_MOMENTUM, VN_RATE, VN_ROOT, VN_STEP, VO_FLAG,
    VO_GLOSS, VO_HIST, VO_LAM, VO_MOST, VO_NUM, VO_STATE, VO_TURN, VO_UP, VS_OPTIM, VS_P, VS_S, VS_STABLE, vs,
)

comptime _NONE = Float32(0)
comptime _ONE = Float32(1)
comptime _TWO = Float32(2)

#: ST_ASIDE's a3: the particles' rows to numbers side by side; back; one row that every particle reads
comptime ASIDE_ROWS = 0
comptime ASIDE_BACK = 1
comptime ASIDE_SHARED = 2


@always_inline
def aside_cell(t: Int, q: StepInts, spec: IP, w: F32P):
    """ST_ASIDE. Particle t mod S's number t // S of a part of a2 numbers a particle, from word a0 to word a1 (a3: ASIDE_*)."""
    var ns = vs(spec, VS_S)
    var i = t // ns
    var s = t - i * ns
    if q.a3 == ASIDE_BACK:
        w[unsafe_offset=q.a1 + s * q.a2 + i] = w[unsafe_offset=q.a0 + t]
    elif q.a3 == ASIDE_SHARED:
        w[unsafe_offset=q.a1 + t] = w[unsafe_offset=q.a0 + i]
    else:
        w[unsafe_offset=q.a1 + t] = w[unsafe_offset=q.a0 + s * q.a2 + i]


@always_inline
def _size(v: Float32) -> Float32:
    return v if v > _NONE else sub(_NONE, v)


@always_inline
def _finite(v: Float32) -> Bool:
    return v - v == _NONE


@always_inline
def optimizer_pull_cell(j: Int, q: StepInts, spec: IP, w: F32P):
    """ST_OPT_PULL. Parameter j of step a0 backward, but for the second derivatives (module note): t into VO_TURN."""
    var np = vs(spec, VS_P)
    var lam = w.unsafe_offset(vs(spec, VO_LAM))
    var turn = w.unsafe_offset(vs(spec, VO_TURN) + j)
    var weight = w[unsafe_offset=vs(spec, VO_GLOSS) + q.a0]
    var g = w[unsafe_offset=vs(spec, VO_UP) + j]
    var x = lam[unsafe_offset=j]
    if vs(spec, VS_STABLE) != 0 and w[unsafe_offset=vs(spec, VO_FLAG)] == _NONE:
        turn[unsafe_offset=0] = _NONE
        if weight != _NONE:  # (its loss or gradient is no number, and neither has a derivative)
            lam[unsafe_offset=j] = qnan()
        return
    if weight != _NONE:
        lam[unsafe_offset=j] = add(x, mul(weight, g))
    var num = w.unsafe_offset(vs(spec, VO_NUM))
    var kind = vs(spec, VS_OPTIM)
    if kind == OP_SGD or kind == OP_MOMENTUM:
        var mass = num[unsafe_offset=VN_MOMENTUM] if kind == OP_MOMENTUM else _NONE
        var a = sub(_NONE, mul(num[unsafe_offset=VN_STEP], x))
        if mass != _NONE:  # (without a mass the step leaves m as it is: sequence/opt_torch_body.mojo)
            a = add(lam[unsafe_offset=np + j], a)
            lam[unsafe_offset=np + j] = mul(mass, a)
        turn[unsafe_offset=0] = a
        return
    var held = False
    if kind == OP_CLIPPED_ADAM:
        held = _size(g) > num[unsafe_offset=VN_CLIP]
    var after = w.unsafe_offset(vs(spec, VO_HIST) + (q.a0 + 1) * 3 * np)
    var b1 = num[unsafe_offset=VN_B1]
    var b2 = num[unsafe_offset=VN_B2]
    var rate = num[unsafe_offset=VN_RATE]
    var root = sq(after[unsafe_offset=2 * np + j])
    var under = add(div(root, num[unsafe_offset=VN_ROOT]), num[unsafe_offset=VN_EPS])
    var a = sub(lam[unsafe_offset=np + j], div(mul(x, rate), under))
    var b = lam[unsafe_offset=2 * np + j]
    if root != _NONE:  # (v' is 0 where every gradient so far was, and m' with it)
        var pulled = div(mul(mul(x, rate), after[unsafe_offset=np + j]), mul(under, under))
        b = add(b, div(pulled, mul(_TWO, mul(num[unsafe_offset=VN_ROOT], root))))
    lam[unsafe_offset=np + j] = mul(b1, a)
    lam[unsafe_offset=2 * np + j] = mul(b2, b)
    turn[unsafe_offset=0] = _NONE if held else add(mul(a, sub(_ONE, b1)), mul(mul(_TWO, b), mul(sub(_ONE, b2), g)))


@always_inline
def most_cell(t: Int, q: StepInts, spec: IP, w: F32P):
    """ST_MOST. The largest size of the direction, and of the state before step a0, over a run of the parameters."""
    var np = vs(spec, VS_P)
    var before = w.unsafe_offset(vs(spec, VO_HIST) + q.a0 * 3 * np)
    var turned = _NONE
    var stood = _NONE
    for j in range(t * FLAG_RUN, min((t + 1) * FLAG_RUN, np)):  # a run of the parameters
        var v = _size(w[unsafe_offset=vs(spec, VO_TURN) + j])
        if v > turned or v != v:
            turned = v
        var x = _size(before[unsafe_offset=j])
        if x > stood or x != x:
            stood = x
    w[unsafe_offset=vs(spec, VO_MOST) + 2 * t] = turned
    w[unsafe_offset=vs(spec, VO_MOST) + 2 * t + 1] = stood


@always_inline
def _runs(spec: IP) -> Int:
    return (vs(spec, VS_P) + FLAG_RUN - 1) // FLAG_RUN


@always_inline
def _reach(spec: IP, w: F32P) -> Float32:
    """h: 0 where the direction is 0."""
    return w[unsafe_offset=vs(spec, VO_MOST) + 2 * _runs(spec)]


@always_inline
def reach_cell(spec: IP, w: F32P):
    """ST_REACH. h of the runs' largest numbers (module note); no number where the direction holds one that is none."""
    var most = w.unsafe_offset(vs(spec, VO_MOST))
    var turned = _NONE
    var stood = _NONE
    for t in range(_runs(spec)):  # the runs of parameters
        var v = most[unsafe_offset=2 * t]
        if v > turned or v != v:
            turned = v
        var x = most[unsafe_offset=2 * t + 1]
        if x > stood or x != x:
            stood = x
    var h = _NONE
    if not _finite(turned):
        h = qnan()
    elif turned != _NONE:
        h = difference_reach_along[DType.float32](VI_APART, stood, turned)
    most[unsafe_offset=2 * _runs(spec)] = h


@always_inline
def shift_cell(j: Int, q: StepInts, spec: IP, w: F32P):
    """ST_SHIFT. The state's number j before step a0, and a1 (1 or -1) times h along the direction."""
    var stood = w[unsafe_offset=vs(spec, VO_HIST) + q.a0 * 3 * vs(spec, VS_P) + j]
    var far = mul(_reach(spec, w), w[unsafe_offset=vs(spec, VO_TURN) + j])
    w[unsafe_offset=vs(spec, VO_STATE) + j] = add(stood, far) if q.a1 > 0 else sub(stood, far)


@always_inline
def curve_cell(t: Int, q: StepInts, spec: IP, w: F32P):
    """ST_CURVE. Word a2 + t takes the numbers' difference from word a0 to word a1 over 2 h."""
    var h = _reach(spec, w)
    if h == _NONE:
        return
    var apart = sub(w[unsafe_offset=q.a0 + t], w[unsafe_offset=q.a1 + t])
    w[unsafe_offset=q.a2 + t] = add(w[unsafe_offset=q.a2 + t], div(apart, mul(_TWO, h)))


@always_inline
def add_cell(t: Int, q: StepInts, w: F32P):
    """ST_ADD. Word a1 + t takes word a0 + t times the weight at word a2, where that is not 0."""
    var weight = w[unsafe_offset=q.a2]
    if weight != _NONE:
        w[unsafe_offset=q.a1 + t] = add(w[unsafe_offset=q.a1 + t], mul(weight, w[unsafe_offset=q.a0 + t]))
