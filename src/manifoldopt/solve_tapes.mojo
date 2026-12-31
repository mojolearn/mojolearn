# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE VECTOR STEPS OF THE OPTIMIZERS AS TAPES (manifoldopt/solve_cells.mojo says when each is run): written once a call for the call's manifold
and method. In the comments x is the point, g its gradient, d the direction, <,> the manifold's inner product at the point named.

Host; once a call. No state."""
from manifoldopt.manifolds import (
    Manifold, OF_DRAW, OF_EMBED, OF_EXP, OF_GRADIENT, OF_HESSIAN, OF_INNER, OF_LOG, OF_MIDDLE, OF_PROJECT, OF_RETRACT, OF_TRANSPORT,
)
from manifoldopt.tape import Tape
from manifoldopt.words import (
    JOB_COST_PULL, JOB_GRADIENT, JOB_GRADIENT_PULL, JOB_HESSIAN, JOB_HESSIAN_PULL, JOB_OPTIMUM_PULL, MF_KNOWN, MF_RECIP, MF_ROOT_BELOW, SC_ALPHA, SC_BETA,
    SC_DD, SC_DF0, SC_GG, SC_GGN, SC_LEN, SC_P1, SC_P2, SC_P3, SC_P4, SC_P5, SC_TURN, SC_W1, SC_W2, SC_W3, SG_AHEAD, SG_ALONG, SG_ANSWER, SG_AWAY,
    SG_CENTRE, SG_DRAW, SG_EDGE, SG_FLOWN, SG_FLY, SG_HALVE, SG_LINE, SG_MAIN, SG_NEXT, SG_OMEGA, SG_OPEN, SG_PRODUCT, SG_PROPOSE, SG_PULL,
    SG_RESET, SG_REST, SG_TAKE, SG_TRY, SG_TURN, SG_TURNED, SM_CONJUGATE, SM_REGION, SM_SWARM,
)


struct SolveRegs(Copyable, Movable):
    """The registers a problem keeps from tape to tape."""

    var x: Int
    var xn: Int
    var eg: Int       # the gradients of the cost in every input of its program: the point's, then args'
    var eh: Int
    var ve: Int
    var sc: Int
    var args: Int
    var given: Int    # the gradient given (a pull), or the tangent of a Hessian
    var g: Int
    var d: Int
    var eta: Int
    var speed: Int
    var two: Int
    var best: Int
    var draws: Int
    var swarm: Int
    var made: Int     # the answer of a job without an optimizer

    def __init__(out self):
        self.x = 0
        self.xn = 0
        self.eg = 0
        self.eh = 0
        self.ve = 0
        self.sc = 0
        self.args = 0
        self.given = 0
        self.g = 0
        self.d = 0
        self.eta = 0
        self.speed = 0
        self.two = 0
        self.best = 0
        self.draws = 0
        self.swarm = 0
        self.made = 0


def _descent(mut t: Tape, man: Manifold, r: SolveRegs, conjugate: Bool):
    """SG_LINE .. SG_NEXT: a direction's products, a point along it, the next direction."""
    var tangent = man.tangent()
    t.begin(SG_LINE)
    man.write(t, OF_INNER, r.x, r.g, r.d, 0, r.sc + SC_DF0)
    man.write(t, OF_INNER, r.x, r.d, r.d, 0, r.sc + SC_DD)
    t.end()
    t.begin(SG_RESET)  # d = -g
    t.line(r.d, -1, r.g, tangent, -1.0)
    man.write(t, OF_INNER, r.x, r.g, r.d, 0, r.sc + SC_DF0)
    man.write(t, OF_INNER, r.x, r.d, r.d, 0, r.sc + SC_DD)
    t.end()
    t.begin(SG_TRY)
    var mark = t.mark()
    var step = t.plus(-1, r.d, tangent, 1.0, r.sc + SC_ALPHA)
    man.write(t, OF_RETRACT, r.x, step, 0, 0, r.xn)
    t.back(mark)
    t.end()
    if not conjugate:
        return
    var fresh = t.reg(tangent)
    var carried = t.reg(tangent)
    t.begin(SG_TURN)
    mark = t.mark()
    var before = t.reg(tangent)
    man.write(t, OF_TRANSPORT, r.x, r.xn, r.g, 0, before)
    man.write(t, OF_TRANSPORT, r.x, r.xn, r.d, 0, carried)
    man.write(t, OF_GRADIENT, r.xn, r.eg, 0, 0, fresh)
    var change = t.plus(fresh, before, tangent, -1.0)
    man.write(t, OF_INNER, r.xn, fresh, fresh, 0, r.sc + SC_GGN)
    man.write(t, OF_INNER, r.xn, change, fresh, 0, r.sc + SC_P1)
    man.write(t, OF_INNER, r.xn, change, carried, 0, r.sc + SC_P2)
    man.write(t, OF_INNER, r.xn, carried, fresh, 0, r.sc + SC_P3)
    man.write(t, OF_INNER, r.xn, before, fresh, 0, r.sc + SC_P4)
    man.write(t, OF_INNER, r.xn, change, change, 0, r.sc + SC_P5)
    man.write(t, OF_INNER, r.xn, carried, carried, 0, r.sc + SC_DD)
    t.back(mark)
    t.end()
    t.begin(SG_NEXT)  # x moves; d = -g' + beta d'
    t.store(r.x, r.xn, man.point())
    t.store(r.g, fresh, tangent)
    t.line(r.d, -1, fresh, tangent, -1.0)
    t.line(r.d, r.d, carried, tangent, 1.0, r.sc + SC_BETA)
    t.end()


def _products(mut t: Tape, man: Manifold, r: SolveRegs, held: Int, d: Int, hd: Int, differs: Bool, args: Int):
    """SG_ALONG and SG_PRODUCT: the Hessian's product hd along the tangent d, from the program's own product with d's direction; or (`differs`) the
    gradient at the retraction of TURN d, carried back, less the gradient `held` here, over TURN."""
    var point = man.point()
    var tangent = man.tangent()
    t.begin(SG_ALONG)
    var mark = t.mark()
    if differs:
        var step = t.plus(-1, d, tangent, 1.0, r.sc + SC_TURN)
        man.write(t, OF_RETRACT, r.x, step, 0, 0, r.ve)
        if args > 0:
            t.store(r.ve + point, r.args, args)
    else:
        man.write(t, OF_EMBED, r.x, d, 0, 0, r.ve)
        if args > 0:
            t.fill(r.ve + point, args, 0.0)
    t.back(mark)
    t.end()
    t.begin(SG_PRODUCT)
    mark = t.mark()
    if differs:
        var there = t.reg(tangent)
        var back = t.reg(tangent)
        man.write(t, OF_GRADIENT, r.ve, r.eh, 0, 0, there)
        man.write(t, OF_TRANSPORT, r.ve, r.x, there, 0, back)
        var change = t.plus(back, held, tangent, -1.0)
        var over = t.map(r.sc + SC_TURN, 1, MF_RECIP)
        t.line(hd, -1, change, tangent, 1.0, over)
    else:
        man.write(t, OF_HESSIAN, r.x, r.eg, r.eh, d, hd)
    man.write(t, OF_INNER, r.x, d, hd, 0, r.sc + SC_P1)
    t.back(mark)
    t.end()


def _region(mut t: Tape, man: Manifold, r: SolveRegs, held: Int, differs: Bool, args: Int):
    """The inner solve of min <g, eta> + <eta, H eta> / 2."""
    var tangent = man.tangent()
    var h_eta = t.reg(tangent)
    var rest = t.reg(tangent)
    var d = t.reg(tangent)
    var hd = t.reg(tangent)
    var next = t.reg(tangent)
    var h_next = t.reg(tangent)
    t.begin(SG_OPEN)
    t.fill(r.eta, tangent, 0.0)
    t.fill(h_eta, tangent, 0.0)
    t.store(rest, r.g, tangent)
    t.line(d, -1, r.g, tangent, -1.0)
    t.end()
    _products(t, man, r, held, d, hd, differs, args)
    t.begin(SG_AHEAD)
    t.line(next, r.eta, d, tangent, 1.0, r.sc + SC_ALPHA)
    t.line(h_next, h_eta, hd, tangent, 1.0, r.sc + SC_ALPHA)
    man.write(t, OF_INNER, r.x, next, r.g, 0, r.sc + SC_P1)
    man.write(t, OF_INNER, r.x, next, h_next, 0, r.sc + SC_P2)
    t.end()
    t.begin(SG_REST)
    t.store(r.eta, next, tangent)
    t.store(h_eta, h_next, tangent)
    t.line(rest, rest, hd, tangent, 1.0, r.sc + SC_ALPHA)
    man.write(t, OF_INNER, r.x, rest, rest, 0, r.sc + SC_P1)
    t.end()
    t.begin(SG_TURNED)  # d = -r + beta d
    t.line(d, -1, d, tangent, 1.0, r.sc + SC_BETA)
    t.line(d, d, rest, tangent, -1.0)
    t.end()
    t.begin(SG_EDGE)
    if held != r.g:  # (the optimum's pull, whose solve has no edge: the length of its answer)
        man.write(t, OF_INNER, r.x, r.eta, r.eta, 0, r.sc + SC_P1)
    else:
        t.line(r.eta, r.eta, d, tangent, 1.0, r.sc + SC_ALPHA)
        t.line(h_eta, h_eta, hd, tangent, 1.0, r.sc + SC_ALPHA)
    t.end()
    t.begin(SG_PROPOSE)
    man.write(t, OF_RETRACT, r.x, r.eta, 0, 0, r.xn)
    man.write(t, OF_INNER, r.x, r.g, r.eta, 0, r.sc + SC_P1)
    man.write(t, OF_INNER, r.x, r.eta, h_eta, 0, r.sc + SC_P2)
    t.end()


def _optimum(mut t: Tape, man: Manifold, r: SolveRegs, held: Int, differs: Bool, args: Int):
    """What stands before and behind the inner solve of an optimum's pull. With w the tangent that the gradient given is (`given`), eta the solve's
    -H^-1 w, the gradient in the parameters is the derivative of the cost's gradient in them along eta."""
    var point = man.point()
    var tangent = man.tangent()
    t.begin(SG_OMEGA)
    t.store(r.x, r.xn, point)
    man.write(t, OF_GRADIENT, r.x, r.eg, 0, 0, held)
    man.write(t, OF_GRADIENT, r.x, r.given, 0, 0, r.g)
    man.write(t, OF_INNER, r.x, r.g, r.g, 0, r.sc + SC_GG)
    t.end()
    t.begin(SG_ANSWER)
    var mark = t.mark()
    if differs:
        var step = t.plus(-1, r.eta, tangent, 1.0, r.sc + SC_TURN)
        man.write(t, OF_RETRACT, r.x, step, 0, 0, r.ve)
        t.store(r.ve + point, r.args, args)
    else:
        man.write(t, OF_EMBED, r.x, r.eta, 0, 0, r.ve)
        t.fill(r.ve + point, args, 0.0)
    t.back(mark)
    t.end()
    t.begin(SG_PULL)
    mark = t.mark()
    if differs:
        var change = t.plus(r.eh + point, r.eg + point, args, -1.0)
        var over = t.map(r.sc + SC_TURN, 1, MF_RECIP)
        t.line(r.made, -1, change, args, 1.0, over)
    else:
        t.store(r.made, r.eh + point, args)
    t.back(mark)
    t.end()


def _population(mut t: Tape, man: Manifold, r: SolveRegs, swarms: Bool):
    """The swarm's moves, or the simplex's."""
    var point = man.point()
    var tangent = man.tangent()
    t.begin(SG_DRAW)
    man.write(t, OF_DRAW, 0, r.draws, r.draws + man.draws, 0, r.xn)
    t.end()
    t.begin(SG_FLOWN)  # a tangent of length 1 at xn
    man.write(t, OF_PROJECT, r.xn, r.draws + 2 * man.draws, 0, 0, r.speed)
    var mark = t.mark()
    var square = t.reg(1)
    man.write(t, OF_INNER, r.xn, r.speed, r.speed, 0, square)
    var scale = t.map(square, 1, MF_ROOT_BELOW)
    t.line(r.speed, -1, r.speed, tangent, 1.0, scale)
    t.back(mark)
    t.end()
    t.begin(SG_FLY)
    if swarms:
        mark = t.mark()
        man.write(t, OF_RETRACT, r.x, r.speed, 0, 0, r.xn)
        var carried = t.reg(tangent)
        var own = t.reg(tangent)
        var all = t.reg(tangent)
        man.write(t, OF_TRANSPORT, r.x, r.xn, r.speed, 0, carried)
        man.write(t, OF_LOG, r.xn, r.two, 0, 0, own)
        man.write(t, OF_LOG, r.xn, r.best, 0, 0, all)
        # (a place that no logarithm reaches, such as the sphere's other end, draws the particle not at all: MF_KNOWN)
        var own_known = t.map(own, tangent, MF_KNOWN)
        var all_known = t.map(all, tangent, MF_KNOWN)
        t.line(r.speed, -1, carried, tangent, 1.0, r.sc + SC_W1)
        t.line(r.speed, r.speed, own_known, tangent, 1.0, r.sc + SC_W2)
        t.line(r.speed, r.speed, all_known, tangent, 1.0, r.sc + SC_W3)
        t.back(mark)
        t.end()
        return
    mark = t.mark()
    var towards = t.reg(tangent)
    man.write(t, OF_LOG, r.best, r.two, 0, 0, towards)
    var towards_known = t.map(towards, tangent, MF_KNOWN)
    t.store(r.speed, towards_known, tangent)
    t.back(mark)
    t.end()
    t.begin(SG_PULL)
    mark = t.mark()
    var way = t.reg(tangent)
    man.write(t, OF_LOG, r.best, r.two, 0, 0, way)
    var way_known = t.map(way, tangent, MF_KNOWN)
    t.line(r.speed, r.speed, way_known, tangent, 1.0, r.sc + SC_P1)
    t.back(mark)
    t.end()
    t.begin(SG_CENTRE)
    man.write(t, OF_EXP, r.best, r.speed, 0, 0, r.xn)
    man.write(t, OF_INNER, r.best, r.speed, r.speed, 0, r.sc + SC_P2)
    t.end()
    t.begin(SG_AWAY)
    mark = t.mark()
    var step = t.plus(-1, r.speed, tangent, 1.0, r.sc + SC_ALPHA)
    man.write(t, OF_RETRACT, r.best, step, 0, 0, r.xn)
    t.back(mark)
    t.end()
    t.begin(SG_HALVE)
    man.write(t, OF_MIDDLE, r.x, r.two, 0, 0, r.xn)
    t.end()


def solve_tapes(mut t: Tape, man: Manifold, job: Int, method: Int, differs: Bool, args: Int, population: Int) -> SolveRegs:
    """The registers and the tapes of a job that evaluates a cost (JOB_GRADIENT .. JOB_OPTIMUM_PULL)."""
    var point = man.point()
    var tangent = man.tangent()
    var r = SolveRegs()
    r.x = t.reg(point)
    r.xn = t.reg(point)
    r.args = t.reg(args)
    r.given = t.reg(max(point, tangent))
    r.eg = t.reg(point + args)
    r.eh = t.reg(point + args)
    r.ve = t.reg(point + args)
    r.sc = t.reg(SC_LEN)
    r.g = t.reg(tangent)
    if job == JOB_COST_PULL:
        r.made = r.eg
        t.begin(SG_MAIN)
        t.line(r.eg, -1, r.eg, point + args, 1.0, r.given)
        t.end()
        return r^
    if job == JOB_GRADIENT or job == JOB_GRADIENT_PULL:
        r.made = r.g
        t.begin(SG_MAIN)
        man.write(t, OF_GRADIENT, r.xn, r.eg, 0, 0, r.g)
        t.end()
        return r^
    if job == JOB_HESSIAN or job == JOB_HESSIAN_PULL:
        r.made = t.reg(tangent)
        t.begin(SG_OMEGA)
        t.store(r.x, r.xn, point)
        man.write(t, OF_GRADIENT, r.x, r.eg, 0, 0, r.g)
        man.write(t, OF_INNER, r.x, r.given, r.given, 0, r.sc + SC_P1)
        t.end()
        _products(t, man, r, r.g, r.given, r.made, differs, args)
        return r^
    if job == JOB_OPTIMUM_PULL:
        var held = t.reg(tangent)
        r.eta = t.reg(tangent)
        r.made = t.reg(args)
        _region(t, man, r, held, differs, args)
        _optimum(t, man, r, held, differs, args)
        return r^
    if method <= SM_REGION:
        r.d = t.reg(tangent)
        r.draws = t.reg(3 * man.draws)
        t.begin(SG_DRAW)
        man.write(t, OF_DRAW, 0, r.draws, r.draws + man.draws, 0, r.xn)
        t.end()
        t.begin(SG_TAKE)  # x moves; d = -g
        t.store(r.x, r.xn, point)
        man.write(t, OF_GRADIENT, r.x, r.eg, 0, 0, r.g)
        man.write(t, OF_INNER, r.x, r.g, r.g, 0, r.sc + SC_GG)
        t.line(r.d, -1, r.g, tangent, -1.0)
        t.end()
        if method == SM_REGION:
            r.eta = t.reg(tangent)
            _region(t, man, r, r.g, differs, args)
        else:
            _descent(t, man, r, method == SM_CONJUGATE)
        return r^
    r.speed = t.reg(tangent)
    r.two = t.reg(point)
    r.best = t.reg(point)
    r.draws = t.reg(3 * man.draws)
    r.swarm = t.reg(population * (2 * point + tangent + 1))
    _population(t, man, r, method == SM_SWARM)
    return r^
