# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FLUX THROUGH A FACE BETWEEN TWO STATES, AND A STATE'S VALUE AT A CELL'S EDGE (lane S15): the formulas of flow/volumes.mojo, each over flow/dual.mojo's
numbers (W their word, K their derivatives), so the step and its transpose read one text. A leaf: arithmetic alone.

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
from core.width_words import uge, ugt, ule, ult, unum
from flow.dual import Dual
from mol.weno5_numbers import WENO5_BEND, WENO5_LEAST, WENO5_SHARE_AHEAD, WENO5_SHARE_FAR, WENO5_SHARE_MIDDLE, WENO5_SLOPE
from pkpd.width_steps import onum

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
def edge_value[W: DType, K: Int, //, EDGE: Int](a: Dual[W, K], b: Dual[W, K], c: Dual[W, K], d: Dual[W, K], e: Dual[W, K]) -> Dual[W, K]:
    comptime if EDGE == EDGE_CELL:
        return c
    elif EDGE == EDGE_WENO5:
        # the three parabolas' values less c, and how rough each is
        var low = b.less(a)
        var back = c.less(b)
        var ahead = d.less(c)
        var high = e.less(d)
        var v0 = back.scaled(onum[W, 5.0 / 6.0]()).less(low.scaled(onum[W, 1.0 / 3.0]()))
        var v1 = back.scaled(onum[W, 1.0 / 6.0]()).plus(ahead.scaled(onum[W, 1.0 / 3.0]()))
        var v2 = ahead.scaled(onum[W, 2.0 / 3.0]()).less(high.scaled(onum[W, 1.0 / 6.0]()))
        var r0 = _rough(back.less(low), back.scaled(unum[W, 3.0]()).less(low))
        var r1 = _rough(ahead.less(back), ahead.plus(back))
        var r2 = _rough(high.less(ahead), ahead.scaled(unum[W, 3.0]()).less(high))
        var w0 = _weight(onum[W, WENO5_SHARE_FAR](), r0)
        var w1 = _weight(onum[W, WENO5_SHARE_MIDDLE](), r1)
        var w2 = _weight(onum[W, WENO5_SHARE_AHEAD](), r2)
        var sum = w0.plus(w1).plus(w2)
        return c.plus(w0.times(v0).plus(w1.times(v1)).plus(w2.times(v2)).over(sum))
    else:
        var back = c.less(b)
        var ahead = d.less(c)
        var none = unum[W, 0.0]()
        if not ((ugt(back.v, none) and ugt(ahead.v, none)) or (ult(back.v, none) and ult(ahead.v, none))):
            return c
        var up = ugt(back.v, none)
        var x = back.size()
        var y = ahead.size()
        var slope: Dual[W, K]
        comptime if EDGE == EDGE_MINMOD:
            slope = x.smaller(y)
        elif EDGE == EDGE_VAN_LEER:
            slope = x.times(y.over(x.plus(y))).scaled(unum[W, 2.0]())
        else:
            slope = x.scaled(unum[W, 2.0]()).smaller(y).larger(x.smaller(y.scaled(unum[W, 2.0]())))
        return c.plus(slope.scaled(unum[W, 0.5]() if up else unum[W, -0.5]()))


@always_inline
def _rough[W: DType, K: Int, //](bend: Dual[W, K], slope: Dual[W, K]) -> Dual[W, K]:
    return bend.times(bend).scaled(onum[W, WENO5_BEND]()).plus(slope.times(slope).scaled(onum[W, WENO5_SLOPE]()))


@always_inline
def _weight[W: DType, K: Int, //](ideal: Scalar[W], rough: Dual[W, K]) -> Dual[W, K]:
    var x = rough.shifted(onum[W, WENO5_LEAST]())
    return Dual[W, K](ideal).over(x.times(x))


@always_inline
def _by[W: DType, K: Int, //, MOVES: Bool](x: Dual[W, K], number: Dual[W, K]) -> Dual[W, K]:
    """x times the system's number."""
    comptime if MOVES:
        return x.times(number)
    else:
        return x.scaled(number.v)


struct Side[W: DType, K: Int](ImplicitlyCopyable, Movable):
    """A state beside a face (module note)."""

    var r: Dual[Self.W, Self.K]
    var n: Dual[Self.W, Self.K]
    var s: Dual[Self.W, Self.K]
    var t: Dual[Self.W, Self.K]
    var p: Dual[Self.W, Self.K]

    @always_inline
    def __init__(out self, r: Dual[Self.W, Self.K], n: Dual[Self.W, Self.K], s: Dual[Self.W, Self.K], t: Dual[Self.W, Self.K], p: Dual[Self.W, Self.K]):
        self.r = r
        self.n = n
        self.s = s
        self.t = t
        self.p = p

    @always_inline
    def sound[SYSTEM: Int, MOVES: Bool](self, number: Dual[Self.W, Self.K]) -> Dual[Self.W, Self.K]:
        comptime if SYSTEM == SYSTEM_EULER:
            return _by[MOVES](self.p, number).over(self.r).root()
        else:
            return _by[MOVES](self.r, number).root()

    @always_inline
    def energy[SYSTEM: Int](self, number: Dual[Self.W, Self.K]) -> Dual[Self.W, Self.K]:
        """E; 0 of the water."""
        comptime if SYSTEM == SYSTEM_EULER:
            var square = self.n.times(self.n).plus(self.s.times(self.s)).plus(self.t.times(self.t))
            return self.p.over(number.shifted(unum[Self.W, -1.0]())).plus(self.r.times(square).scaled(unum[Self.W, 0.5]()))
        else:
            return Dual[Self.W, Self.K](unum[Self.W, 0.0]())


@always_inline
def water_pressure[W: DType, K: Int, //, MOVES: Bool](h: Dual[W, K], gravity: Dual[W, K]) -> Dual[W, K]:
    return _by[MOVES](h.times(h), gravity).scaled(unum[W, 0.5]())


@always_inline
def water_weight[W: DType, //](h: Scalar[W], gravity: Scalar[W]) -> Scalar[W]:
    """The same, a number."""
    return water_pressure[False](Dual[W, 0](h), Dual[W, 0](gravity)).v


@always_inline
def face_flux[W: DType, K: Int, //, SYSTEM: Int, FLUX: Int, MOVES: Bool](l: Side[W, K], r: Side[W, K], number: Dual[W, K]) -> Side[W, K]:
    """The flux of (r, r n, r s, r t, E), in that order, between the sides l and r. `number`: gamma, or g."""
    var cl = l.sound[SYSTEM, MOVES](number)
    var cr = r.sound[SYSTEM, MOVES](number)
    var el = l.energy[SYSTEM](number)
    var er = r.energy[SYSTEM](number)
    comptime if FLUX == FLUX_RUSANOV:
        var a = l.n.size().plus(cl).larger(r.n.size().plus(cr)).scaled(unum[W, 0.5]())
        var fl = _own(l, el)
        var fr = _own(r, er)
        return Side[W, K](_central(fl.r, fr.r, l.r, r.r, a), _central(fl.n, fr.n, l.r.times(l.n), r.r.times(r.n), a),
                          _central(fl.s, fr.s, l.r.times(l.s), r.r.times(r.s), a), _central(fl.t, fr.t, l.r.times(l.t), r.r.times(r.t), a),
                          _central(fl.p, fr.p, el, er, a))
    else:
        var sl = l.n.less(cl).smaller(r.n.less(cr))
        var sr = l.n.plus(cl).larger(r.n.plus(cr))
        if uge(sl.v, unum[W, 0.0]()):
            return _own(l, el)
        if ule(sr.v, unum[W, 0.0]()):
            return _own(r, er)
        comptime if FLUX == FLUX_HLL:
            var fl = _own(l, el)
            var fr = _own(r, er)
            var part = sl.over(sr.less(sl))
            return Side[W, K](_between(fl.r, fr.r, l.r, r.r, sr, part), _between(fl.n, fr.n, l.r.times(l.n), r.r.times(r.n), sr, part),
                              _between(fl.s, fr.s, l.r.times(l.s), r.r.times(r.s), sr, part), _between(fl.t, fr.t, l.r.times(l.t), r.r.times(r.t), sr, part),
                              _between(fl.p, fr.p, el, er, sr, part))
        else:
            # the contact's speed, from the mass that reaches it from either side
            var ml = l.r.times(sl.less(l.n))
            var mr = r.r.times(sr.less(r.n))
            var middle = r.p.less(l.p).plus(ml.times(l.n)).less(mr.times(r.n)).over(ml.less(mr))
            if uge(middle.v, unum[W, 0.0]()):
                return _beside(l, el, sl, ml, middle)
            return _beside(r, er, sr, mr, middle)


@always_inline
def _own[W: DType, K: Int, //](x: Side[W, K], e: Dual[W, K]) -> Side[W, K]:
    """A side's own flux."""
    var m = x.r.times(x.n)
    return Side[W, K](m, m.times(x.n).plus(x.p), m.times(x.s), m.times(x.t), e.plus(x.p).times(x.n))


@always_inline
def _central[W: DType, K: Int, //](fl: Dual[W, K], fr: Dual[W, K], ul: Dual[W, K], ur: Dual[W, K], half_a: Dual[W, K]) -> Dual[W, K]:
    return fl.plus(fr).scaled(unum[W, 0.5]()).less(half_a.times(ur.less(ul)))


@always_inline
def _between[W: DType, K: Int, //](fl: Dual[W, K], fr: Dual[W, K], ul: Dual[W, K], ur: Dual[W, K], sr: Dual[W, K], part: Dual[W, K]) -> Dual[W, K]:
    return fl.plus(part.times(sr.times(ur.less(ul)).less(fr.less(fl))))


@always_inline
def _beside[W: DType, K: Int, //](x: Side[W, K], e: Dual[W, K], speed: Dual[W, K], mass: Dual[W, K], middle: Dual[W, K]) -> Side[W, K]:
    """F + S (U* - U) of the side x whose outer speed is S; mass = r (S - n). Between S and the contact S* the density is r (S - n) / (S - S*), which is
    r + r (S* - n) / (S - S*), the velocity S* and the energy a mass E / r + (S* - n) (S* + p / mass)."""
    var own = _own(x, e)
    var turn = middle.less(x.n)
    var more = x.r.times(turn).over(speed.less(middle))
    var work = x.r.plus(more).times(turn).times(middle.plus(x.p.over(mass)))
    return Side[W, K](own.r.plus(speed.times(more)), own.n.plus(speed.times(more.times(middle).plus(x.r.times(turn)))),
                      own.s.plus(speed.times(more.times(x.s))), own.t.plus(speed.times(more.times(x.t))),
                      own.p.plus(speed.times(more.times(e.over(x.r)).plus(work))))
