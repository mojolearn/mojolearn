# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""QSAR descriptors of the chem family (lane nf-chem, 2026-12-01): one row of DESC_COUNT float32 values per
molecule, one item per molecule, the same statements on the device and the host. Columns, by RDKit's names:

   0 MolWt               average molecular weight: per element the exact count of atoms (hydrogens included),
                         then HeavyAtomMolWt + count_H * weight_H, one rounded multiply-add (`identical_mul_add`);
                         the counts are exact, so no atom order enters.
   1 HeavyAtomMolWt      sum_e count_e * weight_e over the heavy element slots ascending (B, C, N, O, F, Si, P, S,
                         Cl, Se, Br, I), from 0, one rounded multiply-add per slot; then, when the molecule has
                         any, plus the atoms RDKit weighs by their own mass (`isotope_mass` of an isotope-labelled
                         atom, an H atom RemoveHs keeps: `h_atom_kept`) and those of every other element
                         (`elem_weight_other`), summed in atom order. An H atom RemoveHs drops counts as a hydrogen
                         of MolWt only.
   2 HeavyAtomCount      atoms other than H and the wildcard (RDKit: an atomic number above 1).
   3 NumHeteroatoms      atoms other than H and C (RDKit's [!#6;!#1], which a wildcard is).
   4 RingCount           bonds - atoms + connected components (the cyclomatic number = the SSSR size).
   5 NumHDonors          RDKit's Lipinski SMARTS [$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0].
   6 NumHAcceptors       RDKit's [$([O,S;H1;v2]-[!$(*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),
                         $([N;v3;!$(N-*=!@[O,N,P,S])]),$([nH0,o,s;+0]),$([F])].
   7 NHOHCount           hydrogens on N and O.
   8 NOCount             N and O atoms.
   9 NumRotatableBonds   single bonds on no ring between two heavy atoms, each with more than one heavy neighbour
                         and in no triple bond: RDKit's NonStrict pattern [!$(*#*)&!D1]-&!@[!$(*#*)&!D1]
                         (RDKit's default, Strict, also excludes amide C-N, CF3 and t-butyl bonds).
  10 TPSA                Ertl's topological polar surface area over N and O (RDKit's default: S and P excluded):
                         the fragment table in `tpsa_atom`, atoms summed in index order (each add rounded once).
  11 NumValenceElectrons sum over atoms of outer electrons - formal charge + hydrogens held.

Counts are exact integers converted once; the two weights and TPSA are the only float sums, each in the order
stated, every add / multiply-add rounded once (`ftz`, `identical_mul_add`): the same bits on every column.
"""
from checks.numerics import ftz, identical_mul, identical_mul_add
from x_neighbors.fp_cells import FP, IP
from chem.graph import (
    GL, BOND_SINGLE, BOND_DOUBLE, BOND_TRIPLE, BOND_AROMATIC, ELEM_SLOTS, elem_slot, elem_weight, elem_outer,
    elem_weight_other, total_h, heavy_degree, in_three_ring, bond_order2, ring_item,
)

comptime DESC_COUNT = 12

comptime D_MOLWT = 0
comptime D_HEAVY_MOLWT = 1
comptime D_HEAVY_ATOMS = 2
comptime D_HETERO = 3
comptime D_RINGS = 4
comptime D_DONORS = 5
comptime D_ACCEPTORS = 6
comptime D_NHOH = 7
comptime D_NO = 8
comptime D_ROTATABLE = 9
comptime D_TPSA = 10
comptime D_VALENCE_E = 11


def desc_name(k: Int) -> String:
    """The RDKit name of column k."""
    if k == D_MOLWT:
        return "MolWt"
    if k == D_HEAVY_MOLWT:
        return "HeavyAtomMolWt"
    if k == D_HEAVY_ATOMS:
        return "HeavyAtomCount"
    if k == D_HETERO:
        return "NumHeteroatoms"
    if k == D_RINGS:
        return "RingCount"
    if k == D_DONORS:
        return "NumHDonors"
    if k == D_ACCEPTORS:
        return "NumHAcceptors"
    if k == D_NHOH:
        return "NHOHCount"
    if k == D_NO:
        return "NOCount"
    if k == D_ROTATABLE:
        return "NumRotatableBonds"
    if k == D_TPSA:
        return "TPSA"
    return "NumValenceElectrons"


@always_inline
def isotope_mass(z: Int, a: Int) -> Float32:
    """The atomic mass (u) of isotope `a` of element `z`: RDKit's `Atom.GetMass()` of an isotope-labelled atom,
    which MolWt and HeavyAtomMolWt sum in place of the element's average weight (lane oracle-G4c, 2026-12-04:
    the descriptors summed the average weight for [13CH4] and [2H] atoms). Values: AME2020 atomic masses of the
    stable isotopes of the elements with a slot (chem/graph.mojo `elem_slot`) and the common radiolabels. An isotope
    outside this list counts its mass number (within about 0.1 u of the atomic mass)."""
    if z == 1:
        if a == 1:
            return 1.00782503223
        if a == 2:
            return 2.01410177812
        if a == 3:
            return 3.0160492779
    elif z == 5:
        if a == 10:
            return 10.01293695
        if a == 11:
            return 11.00930536
    elif z == 6:
        if a == 11:
            return 11.0114336
        if a == 12:
            return 12.0
        if a == 13:
            return 13.00335483507
        if a == 14:
            return 14.0032419884
    elif z == 7:
        if a == 13:
            return 13.00573861
        if a == 14:
            return 14.00307400443
        if a == 15:
            return 15.00010889888
    elif z == 8:
        if a == 15:
            return 15.0030656
        if a == 16:
            return 15.99491461957
        if a == 17:
            return 16.9991317565
        if a == 18:
            return 17.99915961286
    elif z == 9:
        if a == 18:
            return 18.000938
        if a == 19:
            return 18.99840316273
    elif z == 14:
        if a == 28:
            return 27.97692653465
        if a == 29:
            return 28.9764946649
        if a == 30:
            return 29.973770136
    elif z == 15:
        if a == 31:
            return 30.97376199842
        if a == 32:
            return 31.97390764
        if a == 33:
            return 32.9717257
    elif z == 16:
        if a == 32:
            return 31.9720711744
        if a == 33:
            return 32.9714589098
        if a == 34:
            return 33.967867004
        if a == 35:
            return 34.96903231
        if a == 36:
            return 35.96708071
    elif z == 17:
        if a == 35:
            return 34.968852682
        if a == 36:
            return 35.968306809
        if a == 37:
            return 36.965902602
    elif z == 34:
        if a == 74:
            return 73.922475934
        if a == 75:
            return 74.92252287
        if a == 76:
            return 75.919213704
        if a == 77:
            return 76.919914154
        if a == 78:
            return 77.91730928
        if a == 80:
            return 79.9165218
        if a == 82:
            return 81.9166995
    elif z == 35:
        if a == 76:
            return 75.924542
        if a == 77:
            return 76.921379
        if a == 79:
            return 78.9183376
        if a == 81:
            return 80.9162897
        if a == 82:
            return 81.9168018
    elif z == 53:
        if a == 123:
            return 122.905589
        if a == 124:
            return 123.9062099
        if a == 125:
            return 124.9046294
        if a == 127:
            return 126.9044719
        if a == 129:
            return 128.9049837
        if a == 131:
            return 130.9061263
    elif z == 0:
        return 0.0  # a wildcard's label is no mass
    return Float32(a)


@always_inline
def h_atom_kept(g: IP, w: IP, l: GL, a: Int) -> Bool:
    """Whether H atom a stays an atom under RDKit's default RemoveHs (the sanitised molecule the descriptors stand
    for): an isotope-labelled H, an H with no neighbour, with two or more, or bonded only to H atoms ([H][H]) or to a
    wildcard ([H]*: RDKit's removeDummyNeighbors is False).
    Every other H atom becomes a hydrogen count of its heavy neighbour (lane oracle-G4c, 2026-12-04)."""
    if Int(g[unsafe_offset=l.iso() + a]) != 0:
        return True
    var lo = Int(w[unsafe_offset=l.nlo() + a])
    var hi = Int(w[unsafe_offset=l.nhi() + a])
    if hi - lo != 1:
        return True
    return Int(g[unsafe_offset=l.z() + Int(w[unsafe_offset=l.natom() + lo])]) <= 1


struct AtomBonds(TrivialRegisterPassable):
    """An atom's bonds to heavy neighbours by type (a quadruple bond is in none of the four), its heavy degree and its doubled valence (bond orders x 2 with
    aromatic 3, plus 2 per hydrogen)."""
    var single: Int
    var double: Int
    var triple: Int
    var arom: Int
    var heavy: Int
    var v2: Int

    def __init__(out self, g: IP, w: IP, l: GL, a: Int, th: Int):
        self.single = 0
        self.double = 0
        self.triple = 0
        self.arom = 0
        self.heavy = 0
        self.v2 = 2 * th
        for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
            var v = Int(w[unsafe_offset=l.natom() + k])
            if Int(g[unsafe_offset=l.z() + v]) == 1:
                continue  # an H atom: already in th
            var t = Int(g[unsafe_offset=l.bt() + Int(w[unsafe_offset=l.nbond() + k])])
            self.heavy += 1
            self.v2 += bond_order2(t)
            if t == BOND_DOUBLE:
                self.double += 1
            elif t == BOND_TRIPLE:
                self.triple += 1
            elif t == BOND_AROMATIC:
                self.arom += 1
            elif t == BOND_SINGLE:
                self.single += 1


@always_inline
def _fallback(base: Float32, per_nbr: Float32, n: Int, h: Int) -> Float32:
    """max(0, base - per_nbr * n + 1.5 * h): RDKit's value for an N or O environment outside the table; one rounded
    multiply-add per term, in this order."""
    var v = ftz(identical_mul_add(-per_nbr, Float32(n), base))
    v = ftz(identical_mul_add(Float32(1.5), Float32(h), v))
    return v if v > Float32(0) else Float32(0)


@always_inline
def tpsa_atom(g: IP, w: IP, l: GL, a: Int, th: Int, ab: AtomBonds) -> Float32:
    """Ertl's polar surface contribution of atom a (0 for any element but N and O)."""
    var z = Int(g[unsafe_offset=l.z() + a])
    var chg = Int(g[unsafe_offset=l.chg() + a])
    var aromatic = Int(g[unsafe_offset=l.arom() + a]) != 0
    var n = ab.heavy
    if z == 7:
        if aromatic:
            if th == 0 and chg == 0:
                if ab.arom == 2 and n == 2:
                    return 12.89
                if ab.arom == 3 and n == 3:
                    return 4.41
                if ab.arom == 2 and ab.single == 1 and n == 3:
                    return 4.93
                if ab.arom == 2 and ab.double == 1 and n == 3:
                    return 8.39
            elif th == 0 and chg == 1:
                if ab.arom == 3 and n == 3:
                    return 4.10
                if ab.arom == 2 and ab.single == 1 and n == 3:
                    return 3.88
            elif th == 1 and ab.arom == 2 and n == 2:
                if chg == 0:
                    return 15.79
                if chg == 1:
                    return 14.14
            return _fallback(30.5, 8.2, n, th)
        if th == 0 and chg == 0:
            if n == 1 and ab.triple == 1:
                return 23.79
            if n == 2 and ab.single == 1 and ab.double == 1:
                return 12.36
            if n == 2 and ab.double == 1 and ab.triple == 1:
                return 13.60
            if n == 3 and ab.single == 3:
                return 3.01 if in_three_ring(w, l, a) else 3.24
            if n == 3 and ab.single == 1 and ab.double == 2:
                return 11.68
        elif th == 0 and chg == 1:
            if n == 2 and ab.single == 1 and ab.triple == 1:
                return 4.36
            if n == 3 and ab.single == 2 and ab.double == 1:
                return 3.01
            if n == 4 and ab.single == 4:
                return 0.0
        elif th == 1 and chg == 0:
            if n == 1 and ab.double == 1:
                return 23.85
            if n == 2 and ab.single == 2:
                return 21.94 if in_three_ring(w, l, a) else 12.03
        elif th == 1 and chg == 1:
            if n == 2 and ab.single == 1 and ab.double == 1:
                return 13.97
            if n == 3 and ab.single == 3:
                return 4.44
        elif th == 2 and chg == 0:
            if n == 1 and ab.single == 1:
                return 26.02
        elif th == 2 and chg == 1:
            if n == 1 and ab.double == 1:
                return 25.59
            if n == 2 and ab.single == 2:
                return 16.61
        elif th == 3 and chg == 1:
            if n == 1 and ab.single == 1:
                return 27.64
        return _fallback(30.5, 8.2, n, th)
    if z == 8:
        if aromatic:
            if th == 0 and chg == 0 and ab.arom == 2 and n == 2:
                return 13.14
            return _fallback(28.5, 8.6, n, th)
        if chg == 0:
            if th == 0 and n == 2 and ab.single == 2:
                return 12.53 if in_three_ring(w, l, a) else 9.23
            if th == 0 and n == 1 and ab.double == 1:
                return 17.07
            if th == 1 and n == 1 and ab.single == 1:
                return 20.23
        elif chg == -1:
            if th == 0 and n == 1 and ab.single == 1:
                return 23.06
        return _fallback(28.5, 8.6, n, th)
    return 0.0


@always_inline
def _double_to_onps(g: IP, w: IP, l: GL, x: Int, ring_only_excluded: Bool) -> Bool:
    """Whether atom x has a double bond to O, N, P or S (`ring_only_excluded`: a bond on no ring only, SMARTS =!@)."""
    for k in range(Int(w[unsafe_offset=l.nlo() + x]), Int(w[unsafe_offset=l.nhi() + x])):  # small-loop(degree <= MAX_DEGREE)
        var e = Int(w[unsafe_offset=l.nbond() + k])
        if Int(g[unsafe_offset=l.bt() + e]) != BOND_DOUBLE:
            continue
        if ring_only_excluded and Int(w[unsafe_offset=l.rbond() + e]) != 0:
            continue
        var zz = Int(g[unsafe_offset=l.z() + Int(w[unsafe_offset=l.natom() + k])])
        if zz == 8 or zz == 7 or zz == 15 or zz == 16:
            return True
    return False


@always_inline
def is_donor(g: IP, w: IP, l: GL, a: Int, th: Int, ab: AtomBonds) -> Bool:
    """RDKit's NumHDonors pattern (module docstring)."""
    var z = Int(g[unsafe_offset=l.z() + a])
    var chg = Int(g[unsafe_offset=l.chg() + a])
    var aromatic = Int(g[unsafe_offset=l.arom() + a]) != 0
    if z == 7 and not aromatic:
        return th >= 1 and (ab.v2 == 6 or (ab.v2 == 8 and chg == 1))
    if (z == 8 or z == 16) and not aromatic:
        return th == 1 and chg == 0
    if z == 7 and aromatic:
        return th == 1 and chg == 0
    return False


@always_inline
def is_acceptor(g: IP, w: IP, l: GL, a: Int, th: Int, ab: AtomBonds) -> Bool:
    """RDKit's NumHAcceptors pattern (module docstring)."""
    var z = Int(g[unsafe_offset=l.z() + a])
    var chg = Int(g[unsafe_offset=l.chg() + a])
    var aromatic = Int(g[unsafe_offset=l.arom() + a]) != 0
    if z == 9:
        return True
    if (z == 8 or z == 16) and not aromatic:
        if chg == -1:
            return True
        if th == 0 and ab.v2 == 4:
            return True
        if th == 1 and ab.v2 == 4:
            # [O,S;H1;v2]-[!$(*=[O,N,P,S])]: a single-bonded heavy neighbour with no double bond to O, N, P, S
            for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
                var x = Int(w[unsafe_offset=l.natom() + k])
                if Int(g[unsafe_offset=l.z() + x]) == 1 or Int(g[unsafe_offset=l.bt() + Int(w[unsafe_offset=l.nbond() + k])]) != BOND_SINGLE:
                    continue
                if not _double_to_onps(g, w, l, x, False):
                    return True
        return False
    if z == 7 and not aromatic:
        if ab.v2 != 6:
            return False
        # !$(N-*=!@[O,N,P,S]): no single-bonded neighbour with a non-ring double bond to O, N, P, S
        for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
            var x = Int(w[unsafe_offset=l.natom() + k])
            if Int(g[unsafe_offset=l.bt() + Int(w[unsafe_offset=l.nbond() + k])]) != BOND_SINGLE:
                continue
            if _double_to_onps(g, w, l, x, True):
                return False
        return True
    if aromatic and chg == 0:
        if z == 7:
            return th == 0
        return z == 8 or z == 16
    return False


@always_inline
def _rotatable_end(g: IP, w: IP, l: GL, a: Int) -> Bool:
    """[!$(*#*)&!D1]: more than one heavy neighbour and no triple bond."""
    if heavy_degree(g, w, l, a) <= 1:
        return False
    for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
        if Int(g[unsafe_offset=l.bt() + Int(w[unsafe_offset=l.nbond() + k])]) == BOND_TRIPLE:
            return False
    return True


@always_inline
def descriptor_item(m: Int, g: IP, w: IP, l: GL, res: FP):
    """Molecule m's row of DESC_COUNT values at res[m * DESC_COUNT] (module docstring). Reads the adjacency and ring
    flags `prepare_item` wrote; recounts the components with `ring_item` (the same words again)."""
    var a0 = Int(g[unsafe_offset=l.atom_ptr() + m])
    var a1 = Int(g[unsafe_offset=l.atom_ptr() + m + 1])
    var b0 = Int(g[unsafe_offset=l.bond_ptr() + m])
    var b1 = Int(g[unsafe_offset=l.bond_ptr() + m + 1])
    var counts = Array[Int, ELEM_SLOTS](fill=0)
    var heavy = 0
    var hetero = 0
    var donors = 0
    var acceptors = 0
    var nhoh = 0
    var no = 0
    var valence_e = 0
    var tpsa = Float32(0)
    # Atoms RDKit weighs by their own mass, outside the per-element counts: an isotope-labelled atom (its isotope's
    # mass), an H atom RemoveHs keeps (it stays an atom, so HeavyAtomMolWt carries it too), and an atom of an element
    # without a slot. Summed in atom
    # index order, each add rounded once; zero atoms of either kind leave both weights' bits unchanged.
    var own_wt = Float32(0)
    var owns = False
    for a in range(a0, a1):
        var z = Int(g[unsafe_offset=l.z() + a])
        var hs = Int(g[unsafe_offset=l.hs() + a])
        var iso = Int(g[unsafe_offset=l.iso() + a])
        if iso != 0:
            own_wt = ftz(own_wt + isotope_mass(z, iso))
            owns = True
        elif z == 1 and h_atom_kept(g, w, l, a):
            own_wt = ftz(own_wt + elem_weight(0))
            owns = True
        else:
            var slot = elem_slot(z)
            if slot >= 0:
                counts[slot] += 1
            else:  # an element without a slot (Na, Fe, Pt, ...), by its own weight
                own_wt = ftz(own_wt + elem_weight_other(z))
                owns = True
        counts[0] += hs  # the hydrogens held (H atoms of the graph are counted as atoms above)
        valence_e += elem_outer(z) - Int(g[unsafe_offset=l.chg() + a]) + hs
        if z == 1:
            continue
        heavy += 1 if z != 0 else 0  # a wildcard is a heteroatom and no heavy atom
        if z != 6:
            hetero += 1
        var th = total_h(g, w, l, a)
        var ab = AtomBonds(g, w, l, a, th)
        if z == 7 or z == 8:
            no += 1
            nhoh += th
        if is_donor(g, w, l, a, th, ab):
            donors += 1
        if is_acceptor(g, w, l, a, th, ab):
            acceptors += 1
        tpsa = ftz(tpsa + tpsa_atom(g, w, l, a, th, ab))
    var rotatable = 0
    for e in range(b0, b1):
        if Int(g[unsafe_offset=l.bt() + e]) != BOND_SINGLE or Int(w[unsafe_offset=l.rbond() + e]) != 0:
            continue
        var u = Int(g[unsafe_offset=l.bb() + e])
        var v = Int(g[unsafe_offset=l.be() + e])
        if Int(g[unsafe_offset=l.z() + u]) == 1 or Int(g[unsafe_offset=l.z() + v]) == 1:
            continue
        if _rotatable_end(g, w, l, u) and _rotatable_end(g, w, l, v):
            rotatable += 1
    var components = ring_item(m, g, w, l)
    var rings = (b1 - b0) - (a1 - a0) + components
    var heavy_wt = Float32(0)
    for s in range(1, ELEM_SLOTS):
        heavy_wt = ftz(identical_mul_add(Float32(counts[s]), elem_weight(s), heavy_wt))
    if owns:
        heavy_wt = ftz(heavy_wt + own_wt)
    var wt = ftz(identical_mul_add(Float32(counts[0]), elem_weight(0), heavy_wt))
    var o = m * DESC_COUNT
    res[unsafe_offset=o + D_MOLWT] = wt
    res[unsafe_offset=o + D_HEAVY_MOLWT] = heavy_wt
    res[unsafe_offset=o + D_HEAVY_ATOMS] = Float32(heavy)
    res[unsafe_offset=o + D_HETERO] = Float32(hetero)
    res[unsafe_offset=o + D_RINGS] = Float32(rings)
    res[unsafe_offset=o + D_DONORS] = Float32(donors)
    res[unsafe_offset=o + D_ACCEPTORS] = Float32(acceptors)
    res[unsafe_offset=o + D_NHOH] = Float32(nhoh)
    res[unsafe_offset=o + D_NO] = Float32(no)
    res[unsafe_offset=o + D_ROTATABLE] = Float32(rotatable)
    res[unsafe_offset=o + D_TPSA] = tpsa
    res[unsafe_offset=o + D_VALENCE_E] = Float32(valence_e)
