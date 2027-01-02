# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FLUX THROUGH A FACE BETWEEN TWO STATES, AND A STATE'S VALUE AT A CELL'S EDGE (lane S15): the formulas of flow/volumes.mojo, each over flow/dual.mojo's
numbers, so the step and its transpose read one text. A leaf: arithmetic alone.

THE SYSTEMS. A side is (r, n, s, t, p): density, the velocity across the face, the two along it, pressure. What is kept is (r, r n, r s, r t, E) and its flux
(r n, r n^2 + p, r n s, r n t, (E + p) n).
  SYSTEM_EULER  E = p / (gamma - 1) + r |u|^2 / 2, sound c = sqrt(gamma p / r)
  SYSTEM_WATER  the shallow water: r the depth h, p = g h^2 / 2, c = sqrt(g h), no E

THE FLUXES (E. F. Toro, Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., chapters 10 and 12), a the greater |n| + c, S_L the least n - c and
S_R the greatest n + c of the two sides:
  FLUX_RUSANOV  (F_L + F_R) / 2 - a (U_R - U_L) / 2
  FLUX_HLL      F_L + S_L (S_R (U_R - U_L) - (F_R - F_L)) / (S_R - S_L) between the two speeds, a side's own beyond them
  FLUX_HLLC     the same with the contact's speed S* between: F_L + S_L (U*_L - U_L) where S* >= 0, and so on the right
Each is written as a side's flux and a correction that is 0 to the bit between equal sides at rest.

THE EDGES, the value at the upper edge of the third of five cells a, b, c, d, e:
  EDGE_CELL     c: first order
  EDGE_MINMOD, EDGE_VAN_LEER, EDGE_SUPERBEE   c + half the slope, limited between c - b and d - c (B. van Leer's MUSCL; P. K. Sweby, SIAM J. Numer. Anal. 21 (1984) 995)
  EDGE_WENO5    G.-S. Jiang and C.-W. Shu, J. Comput. Phys. 126 (1996) 202, fifth order where the solution is smooth
each as c and a combination of differences: cells alike give c to the bit.

WHAT IS SHARED, AND WITH WHOM. The numbers of WENO are mol/weno5_numbers.mojo's, which pde.method_of_lines reads too: there the scheme is operations written into a
saved program, here a kernel of cells has no program to run, and one text can not be both. pde.shallow_water's Rusanov flux (pde/pde_body.mojo `pde_sw_face`) is a
kernel of its own, tuned whole, of the conserved numbers of a flat bed; here the sides are made of reconstructed velocities and carry derivatives. The
verify test identity.s15.water-as-pde compares the two: the same step of the same water.

THE NUMBER of a system, gamma or g, is a `Dual` too. Where MOVES it has derivatives, which the transpose asks for in a launch of its own; else it is
taken as the constant that it is, and costs what a constant does.

State: none."""
from flow.dual import Dual
from mol.weno5_numbers import WENO5_BEND, WENO5_LEAST, WENO5_SHARE_AHEAD, WENO5_SHARE_FAR, WENO5_SHARE_MIDDLE, WENO5_SLOPE

comptime SYSTEM_EULER = 0
comptime SYSTEM_WATER = 1

comptime FLUX_RUSANOV = 0
comptime FLUX_HLL = 1
comptime FLUX_HLLC = 2

comptime EDGE_CELL = 0
comptime EDGE_MINMOD = 1
comptime EDGE_VAN_LEER = 2
comptime EDGE_SUPERBEE = 3
comptime EDGE_WENO5 = 4


@always_inline
def edge_reach[EDGE: Int]() -> Int:
    """How many cells on either side of a face the values on its two sides read."""
    comptime if EDGE == EDGE_CELL:
        return 1
    elif EDGE == EDGE_WENO5:
        return 3
    else:
        return 2


@always_inline
def edge_value[EDGE: Int, W: Int](a: Dual[W], b: Dual[W], c: Dual[W], d: Dual[W], e: Dual[W]) -> Dual[W]:
    comptime if EDGE == EDGE_CELL:
        return c
    elif EDGE == EDGE_WENO5:
        # the three parabolas' values less c, and how rough each is
        var low = b.less(a)
        var back = c.less(b)
        var ahead = d.less(c)
        var high = e.less(d)
        var v0 = back.scaled(Float32(5.0 / 6.0)).less(low.scaled(Float32(1.0 / 3.0)))
        var v1 = back.scaled(Float32(1.0 / 6.0)).plus(ahead.scaled(Float32(1.0 / 3.0)))
        var v2 = ahead.scaled(Float32(2.0 / 3.0)).less(high.scaled(Float32(1.0 / 6.0)))
        var r0 = _rough(back.less(low), back.scaled(Float32(3)).less(low))
        var r1 = _rough(ahead.less(back), ahead.plus(back))
        var r2 = _rough(high.less(ahead), ahead.scaled(Float32(3)).less(high))
        var w0 = _weight(Float32(WENO5_SHARE_FAR), r0)
        var w1 = _weight(Float32(WENO5_SHARE_MIDDLE), r1)
        var w2 = _weight(Float32(WENO5_SHARE_AHEAD), r2)
        var sum = w0.plus(w1).plus(w2)
        return c.plus(w0.times(v0).plus(w1.times(v1)).plus(w2.times(v2)).over(sum))
    else:
        var back = c.less(b)
        var ahead = d.less(c)
        if not ((back.v > Float32(0) and ahead.v > Float32(0)) or (back.v < Float32(0) and ahead.v < Float32(0))):
            return c
        var up = back.v > Float32(0)
        var x = back.size()
        var y = ahead.size()
        var slope: Dual[W]
        comptime if EDGE == EDGE_MINMOD:
            slope = x.smaller(y)
        elif EDGE == EDGE_VAN_LEER:
            slope = x.times(y.over(x.plus(y))).scaled(Float32(2))
        else:
            slope = x.scaled(Float32(2)).smaller(y).larger(x.smaller(y.scaled(Float32(2))))
        return c.plus(slope.scaled(Float32(0.5) if up else Float32(-0.5)))


@always_inline
def _rough[W: Int](bend: Dual[W], slope: Dual[W]) -> Dual[W]:
    return bend.times(bend).scaled(Float32(WENO5_BEND)).plus(slope.times(slope).scaled(Float32(WENO5_SLOPE)))


@always_inline
def _weight[W: Int](ideal: Float32, rough: Dual[W]) -> Dual[W]:
    var x = rough.shifted(Float32(WENO5_LEAST))
    return Dual[W](ideal).over(x.times(x))


@always_inline
def _by[MOVES: Bool, W: Int](x: Dual[W], number: Dual[W]) -> Dual[W]:
    """x times the system's number."""
    comptime if MOVES:
        return x.times(number)
    else:
        return x.scaled(number.v)


struct Side[W: Int](ImplicitlyCopyable, Movable):
    """A state beside a face (module note)."""

    var r: Dual[Self.W]
    var n: Dual[Self.W]
    var s: Dual[Self.W]
    var t: Dual[Self.W]
    var p: Dual[Self.W]

    @always_inline
    def __init__(out self, r: Dual[Self.W], n: Dual[Self.W], s: Dual[Self.W], t: Dual[Self.W], p: Dual[Self.W]):
        self.r = r
        self.n = n
        self.s = s
        self.t = t
        self.p = p

    @always_inline
    def sound[SYSTEM: Int, MOVES: Bool](self, number: Dual[Self.W]) -> Dual[Self.W]:
        comptime if SYSTEM == SYSTEM_EULER:
            return _by[MOVES, Self.W](self.p, number).over(self.r).root()
        else:
            return _by[MOVES, Self.W](self.r, number).root()

    @always_inline
    def energy[SYSTEM: Int](self, number: Dual[Self.W]) -> Dual[Self.W]:
        """E; 0 of the water."""
        comptime if SYSTEM == SYSTEM_EULER:
            var square = self.n.times(self.n).plus(self.s.times(self.s)).plus(self.t.times(self.t))
            return self.p.over(number.shifted(Float32(-1))).plus(self.r.times(square).scaled(Float32(0.5)))
        else:
            return Dual[Self.W](Float32(0))


@always_inline
def water_pressure[MOVES: Bool, W: Int](h: Dual[W], gravity: Dual[W]) -> Dual[W]:
    return _by[MOVES, W](h.times(h), gravity).scaled(Float32(0.5))


@always_inline
def water_weight(h: Float32, gravity: Float32) -> Float32:
    """The same, a number."""
    return water_pressure[False, 0](Dual[0](h), Dual[0](gravity)).v


@always_inline
def face_flux[SYSTEM: Int, FLUX: Int, W: Int, MOVES: Bool](l: Side[W], r: Side[W], number: Dual[W]) -> Side[W]:
    """The flux of (r, r n, r s, r t, E), in that order, between the sides l and r. `number`: gamma, or g."""
    var cl = l.sound[SYSTEM, MOVES](number)
    var cr = r.sound[SYSTEM, MOVES](number)
    var el = l.energy[SYSTEM](number)
    var er = r.energy[SYSTEM](number)
    comptime if FLUX == FLUX_RUSANOV:
        var a = l.n.size().plus(cl).larger(r.n.size().plus(cr)).scaled(Float32(0.5))
        var fl = _own(l, el)
        var fr = _own(r, er)
        return Side[W](_central(fl.r, fr.r, l.r, r.r, a), _central(fl.n, fr.n, l.r.times(l.n), r.r.times(r.n), a),
                       _central(fl.s, fr.s, l.r.times(l.s), r.r.times(r.s), a), _central(fl.t, fr.t, l.r.times(l.t), r.r.times(r.t), a),
                       _central(fl.p, fr.p, el, er, a))
    else:
        var sl = l.n.less(cl).smaller(r.n.less(cr))
        var sr = l.n.plus(cl).larger(r.n.plus(cr))
        if sl.v >= Float32(0):
            return _own(l, el)
        if sr.v <= Float32(0):
            return _own(r, er)
        comptime if FLUX == FLUX_HLL:
            var fl = _own(l, el)
            var fr = _own(r, er)
            var part = sl.over(sr.less(sl))
            return Side[W](_between(fl.r, fr.r, l.r, r.r, sr, part), _between(fl.n, fr.n, l.r.times(l.n), r.r.times(r.n), sr, part),
                           _between(fl.s, fr.s, l.r.times(l.s), r.r.times(r.s), sr, part), _between(fl.t, fr.t, l.r.times(l.t), r.r.times(r.t), sr, part),
                           _between(fl.p, fr.p, el, er, sr, part))
        else:
            # the contact's speed, from the mass that reaches it from either side
            var ml = l.r.times(sl.less(l.n))
            var mr = r.r.times(sr.less(r.n))
            var middle = r.p.less(l.p).plus(ml.times(l.n)).less(mr.times(r.n)).over(ml.less(mr))
            if middle.v >= Float32(0):
                return _beside(l, el, sl, ml, middle)
            return _beside(r, er, sr, mr, middle)


@always_inline
def _own[W: Int](x: Side[W], e: Dual[W]) -> Side[W]:
    """A side's own flux."""
    var m = x.r.times(x.n)
    return Side[W](m, m.times(x.n).plus(x.p), m.times(x.s), m.times(x.t), e.plus(x.p).times(x.n))


@always_inline
def _central[W: Int](fl: Dual[W], fr: Dual[W], ul: Dual[W], ur: Dual[W], half_a: Dual[W]) -> Dual[W]:
    return fl.plus(fr).scaled(Float32(0.5)).less(half_a.times(ur.less(ul)))


@always_inline
def _between[W: Int](fl: Dual[W], fr: Dual[W], ul: Dual[W], ur: Dual[W], sr: Dual[W], part: Dual[W]) -> Dual[W]:
    return fl.plus(part.times(sr.times(ur.less(ul)).less(fr.less(fl))))


@always_inline
def _beside[W: Int](x: Side[W], e: Dual[W], speed: Dual[W], mass: Dual[W], middle: Dual[W]) -> Side[W]:
    """F + S (U* - U) of the side x whose outer speed is S; mass = r (S - n). Between S and the contact S* the density is r (S - n) / (S - S*), which is
    r + r (S* - n) / (S - S*), the velocity S* and the energy a mass E / r + (S* - n) (S* + p / mass)."""
    var own = _own(x, e)
    var turn = middle.less(x.n)
    var more = x.r.times(turn).over(speed.less(middle))
    var work = x.r.plus(more).times(turn).times(middle.plus(x.p.over(mass)))
    return Side[W](own.r.plus(speed.times(more)), own.n.plus(speed.times(more.times(middle).plus(x.r.times(turn)))),
                   own.s.plus(speed.times(more.times(x.s))), own.t.plus(speed.times(more.times(x.t))),
                   own.p.plus(speed.times(more.times(e.over(x.r)).plus(work))))
