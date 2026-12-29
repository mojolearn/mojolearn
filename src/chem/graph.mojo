# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The molecular graph of the chem family (lane nf-chem, 2026-12-01): its packed layout, the element tables and the
per-molecule items every chem operation runs first (validation, adjacency, ring bonds). Written once; the device
driver (chem/chem_dev.mojo, one thread per molecule) and the host driver (chem/chem_host.mojo, molecules across the
host's cores) call the same items, so both columns write the same words.

THE GRAPH (one Int32 buffer, `GL` gives the offsets; M molecules, A atoms, B bonds in all):
  atom_ptr[M + 1]   molecule m owns atoms [atom_ptr[m], atom_ptr[m + 1])
  atomic_num[A]     the element, 1 .. 118; 0 is a SMILES wildcard '*', an atom of no known element
  formal_charge[A]
  is_aromatic[A]    0 / 1
  num_hs[A]         hydrogens held by the atom (implicit or bracket H), not counting H atoms that are graph atoms
  isotope[A]        0 when none was given
  bond_ptr[M + 1]   molecule m owns bonds [bond_ptr[m], bond_ptr[m + 1])
  bond_begin[B], bond_end[B]   GLOBAL atom indices, inside the bond's molecule (PyG's batched edge_index)
  bond_type[B]      RDKit's BondType numbers: 1 single, 2 double, 3 triple, 4 quadruple, 12 aromatic
  chirality[A]      a tetrahedral centre's handedness, 0 none: seen from the atom's first neighbour, the others in
                    ascending bond order and then its held hydrogen (or lone pair) run anticlockwise (1) or clockwise
                    (2). Last, so an operation that does not read it does not upload it (`plain_words`)

THE WORKSPACE (one Int32 buffer of `GL.work_words()`; every molecule writes only its own atoms' and bonds' slots):
  nbr_lo[A], nbr_hi[A]          atom a's neighbours are nbr_atom / nbr_bond[nbr_lo[a] .. nbr_hi[a]), in ascending bond
                                order; molecule m's slots start at 2 * bond_ptr[m]
  nbr_atom[2B], nbr_bond[2B]
  ring_bond[B]                  1 when the bond lies on a cycle (it is not a bridge)
  ring_atom[A]                  1 when the atom has a ring bond
  disc[A], low[A], it[A], pbond[A], stack[A]    the bridge search's state

Hydrogen atoms that are graph atoms ([H] in a SMILES, Z = 1) are kept: every chem operation counts them into their
neighbour's hydrogens (`total_h`) and skips them as heavy atoms, which is what RDKit's RemoveHs leaves.

Everything here is integer arithmetic: no float, no tie that a float decides.
"""
# lane w814: x_neighbors/fp_cells.mojo's own spelling of the pointer, restated, not imported: that import put the
# fingerprint cells and the pairwise distance body into the seven neural libraries, whose graph layers read this file
comptime IP = MutPointer[Int32, MutAnyOrigin]
comptime UP = MutPointer[UInt32, MutAnyOrigin]

#: RDKit's BondType numbers.
comptime BOND_SINGLE = 1
comptime BOND_DOUBLE = 2
comptime BOND_TRIPLE = 3
comptime BOND_QUADRUPLE = 4
comptime BOND_AROMATIC = 12

#: The chirality words (the module note).
comptime CHI_ANTICLOCKWISE = 1
comptime CHI_CLOCKWISE = 2

#: The most bonds one atom may have (hypervalent sulfur has six). A per-thread sort of an atom's neighbours holds
#: this many entries; a molecule with a busier atom is refused by name (`graph_check_item`).
comptime MAX_DEGREE = 8

#: The status words of `graph_check_item` (0 is a valid molecule).
comptime GC_OK = 0
comptime GC_PTR = 1
comptime GC_BOND_ATOM = 2
comptime GC_SELF_BOND = 3
comptime GC_BOND_TYPE = 4
comptime GC_ELEMENT = 5
comptime GC_HS = 6
comptime GC_DEGREE = 7
comptime GC_AROMATIC = 8
comptime GC_CHIRALITY = 9


def graph_check_text(code: Int) -> String:
    """The words of a `graph_check_item` status."""
    if code == GC_PTR:
        return "its atom_ptr / bond_ptr range is out of order or outside the arrays"
    if code == GC_BOND_ATOM:
        return "a bond names an atom outside its molecule"
    if code == GC_SELF_BOND:
        return "a bond joins an atom to itself"
    if code == GC_BOND_TYPE:
        return "a bond_type is not 1, 2, 3, 4 or 12 (single, double, triple, quadruple, aromatic)"
    if code == GC_ELEMENT:
        return "an atomic_num is not an element's (1 to 118) or 0, the wildcard's"
    if code == GC_CHIRALITY:
        return "a chirality is not 0, 1 or 2 (none, anticlockwise, clockwise)"
    if code == GC_HS:
        return "a num_hs or isotope is negative"
    if code == GC_DEGREE:
        return "an atom has more than " + String(MAX_DEGREE) + " bonds"
    if code == GC_AROMATIC:
        return "an is_aromatic flag is not 0 or 1"
    return "it is not a valid molecular graph"


struct GL(TrivialRegisterPassable):
    """The offsets of the packed graph and of the workspace for M molecules, A atoms and B bonds. Passed by value
    (three Ints in registers): no callee reads a field through a reference (AGENTS.md part 6, the NVIDIA rule)."""
    var m: Int
    var a: Int
    var b: Int

    def __init__(out self, m: Int, a: Int, b: Int):
        self.m = m
        self.a = a
        self.b = b

    # ---- the graph
    @always_inline
    def atom_ptr(self) -> Int:
        return 0

    @always_inline
    def z(self) -> Int:
        return self.m + 1

    @always_inline
    def chg(self) -> Int:
        return self.m + 1 + self.a

    @always_inline
    def arom(self) -> Int:
        return self.m + 1 + 2 * self.a

    @always_inline
    def hs(self) -> Int:
        return self.m + 1 + 3 * self.a

    @always_inline
    def iso(self) -> Int:
        return self.m + 1 + 4 * self.a

    @always_inline
    def bond_ptr(self) -> Int:
        return self.m + 1 + 5 * self.a

    @always_inline
    def bb(self) -> Int:
        return 2 * (self.m + 1) + 5 * self.a

    @always_inline
    def be(self) -> Int:
        return 2 * (self.m + 1) + 5 * self.a + self.b

    @always_inline
    def bt(self) -> Int:
        return 2 * (self.m + 1) + 5 * self.a + 2 * self.b

    @always_inline
    def chi(self) -> Int:
        return 2 * (self.m + 1) + 5 * self.a + 3 * self.b

    @always_inline
    def plain_words(self) -> Int:
        """The words before the chirality: what every operation that does not read it takes to the device."""
        return self.chi()

    @always_inline
    def graph_words(self) -> Int:
        return self.chi() + self.a

    # ---- the workspace
    @always_inline
    def nlo(self) -> Int:
        return 0

    @always_inline
    def nhi(self) -> Int:
        return self.a

    @always_inline
    def natom(self) -> Int:
        return 2 * self.a

    @always_inline
    def nbond(self) -> Int:
        return 2 * self.a + 2 * self.b

    @always_inline
    def rbond(self) -> Int:
        return 2 * self.a + 4 * self.b

    @always_inline
    def ratom(self) -> Int:
        return 2 * self.a + 5 * self.b

    @always_inline
    def disc(self) -> Int:
        return 3 * self.a + 5 * self.b

    @always_inline
    def low(self) -> Int:
        return 4 * self.a + 5 * self.b

    @always_inline
    def it(self) -> Int:
        return 5 * self.a + 5 * self.b

    @always_inline
    def pbond(self) -> Int:
        return 6 * self.a + 5 * self.b

    @always_inline
    def stack(self) -> Int:
        return 7 * self.a + 5 * self.b

    @always_inline
    def work_words(self) -> Int:
        return max(8 * self.a + 5 * self.b, 1)


# ------------------------------------------------------------------ elements


@always_inline
def elem_supported(z: Int) -> Bool:
    """The 118 elements, and 0, the wildcard."""
    return z >= 0 and z <= 118


@always_inline
def elem_slot(z: Int) -> Int:
    """The slot (0 .. ELEM_SLOTS - 1) of an element the descriptors count atom by atom and the neural operators encode:
    H, B, C, N, O, F, Si, P, S, Cl, Se, Br, I; -1 for every other element (its weight is `elem_weight_other`)."""
    if z == 1:
        return 0
    if z == 5:
        return 1
    if z == 6:
        return 2
    if z == 7:
        return 3
    if z == 8:
        return 4
    if z == 9:
        return 5
    if z == 14:
        return 6
    if z == 15:
        return 7
    if z == 16:
        return 8
    if z == 17:
        return 9
    if z == 34:
        return 10
    if z == 35:
        return 11
    if z == 53:
        return 12
    return -1


comptime ELEM_SLOTS = 13


@always_inline
def elem_outer(z: Int) -> Int:
    """Outer-shell (valence) electrons of the neutral atom: a main-group element's group (He 2, the other noble gases
    8), which is RDKit's nOuterElecs; any other element's by `_outer_other`; the wildcard's 0."""
    if z == 1:
        return 1
    if z == 5:
        return 3
    if z == 6 or z == 14:
        return 4
    if z == 7 or z == 15:
        return 5
    if z == 8 or z == 16 or z == 34:
        return 6
    if z == 9 or z == 17 or z == 35 or z == 53:
        return 7
    return _outer_other(z)


def _outer_other(z: Int) -> Int:
    """The electrons outside the noble-gas core, with a filled d shell left out from group 13 on and a filled f shell
    from group 3 (Lu, Lr) on: the group of a main-group element, 3 .. 12 for a transition metal (Fe 8, Zn 12), 3 .. 16
    for La .. Yb and Ac .. No."""
    if z <= 2:
        return z
    if z <= 10:
        return z - 2
    if z <= 18:
        return z - 10
    if z <= 54:
        var k = z - (18 if z <= 36 else 36)
        return k if k <= 12 else k - 10
    var k = z - (54 if z <= 86 else 86)
    if k <= 16:
        return k
    return k - 14 if k <= 26 else k - 24


def elem_weight_other(z: Int) -> Float32:
    """The standard atomic weight of an element without a slot (IUPAC's abridged values to three decimals; for an
    element with no stable isotope the mass number of its longest-lived one); 0 for the wildcard."""
    if z == 2:
        return 4.003
    if z == 3:
        return 6.94
    if z == 4:
        return 9.012
    if z == 10:
        return 20.180
    if z == 11:
        return 22.990
    if z == 12:
        return 24.305
    if z == 13:
        return 26.982
    if z == 18:
        return 39.95
    if z == 19:
        return 39.098
    if z == 20:
        return 40.078
    if z == 21:
        return 44.956
    if z == 22:
        return 47.867
    if z == 23:
        return 50.942
    if z == 24:
        return 51.996
    if z == 25:
        return 54.938
    if z == 26:
        return 55.845
    if z == 27:
        return 58.933
    if z == 28:
        return 58.693
    if z == 29:
        return 63.546
    if z == 30:
        return 65.38
    if z == 31:
        return 69.723
    if z == 32:
        return 72.630
    if z == 33:
        return 74.922
    if z == 36:
        return 83.798
    if z == 37:
        return 85.468
    if z == 38:
        return 87.62
    if z == 39:
        return 88.906
    if z == 40:
        return 91.224
    if z == 41:
        return 92.906
    if z == 42:
        return 95.95
    if z == 43:
        return 97.0
    if z == 44:
        return 101.07
    if z == 45:
        return 102.906
    if z == 46:
        return 106.42
    if z == 47:
        return 107.868
    if z == 48:
        return 112.414
    if z == 49:
        return 114.818
    if z == 50:
        return 118.710
    if z == 51:
        return 121.760
    if z == 52:
        return 127.60
    if z == 54:
        return 131.293
    if z == 55:
        return 132.905
    if z == 56:
        return 137.327
    if z == 57:
        return 138.905
    if z == 58:
        return 140.116
    if z == 59:
        return 140.908
    if z == 60:
        return 144.242
    if z == 61:
        return 145.0
    if z == 62:
        return 150.36
    if z == 63:
        return 151.964
    if z == 64:
        return 157.25
    if z == 65:
        return 158.925
    if z == 66:
        return 162.500
    if z == 67:
        return 164.930
    if z == 68:
        return 167.259
    if z == 69:
        return 168.934
    if z == 70:
        return 173.045
    if z == 71:
        return 174.967
    if z == 72:
        return 178.486
    if z == 73:
        return 180.948
    if z == 74:
        return 183.84
    if z == 75:
        return 186.207
    if z == 76:
        return 190.23
    if z == 77:
        return 192.217
    if z == 78:
        return 195.084
    if z == 79:
        return 196.967
    if z == 80:
        return 200.592
    if z == 81:
        return 204.38
    if z == 82:
        return 207.2
    if z == 83:
        return 208.980
    if z == 84:
        return 209.0
    if z == 85:
        return 210.0
    if z == 86:
        return 222.0
    if z == 87:
        return 223.0
    if z == 88:
        return 226.0
    if z == 89:
        return 227.0
    if z == 90:
        return 232.038
    if z == 91:
        return 231.036
    if z == 92:
        return 238.029
    if z == 93:
        return 237.0
    if z == 94:
        return 244.0
    if z == 95:
        return 243.0
    if z == 96 or z == 97:
        return 247.0
    if z == 98:
        return 251.0
    if z == 99:
        return 252.0
    if z == 100:
        return 257.0
    if z == 101:
        return 258.0
    if z == 102:
        return 259.0
    if z == 103:
        return 262.0
    if z == 104:
        return 267.0
    if z == 105:
        return 268.0
    if z == 106 or z == 108:
        return 269.0
    if z == 107:
        return 270.0
    if z == 109:
        return 277.0
    if z == 110:
        return 281.0
    if z == 111:
        return 282.0
    if z == 112:
        return 285.0
    if z == 113:
        return 286.0
    if z == 114:
        return 290.0
    if z == 115:
        return 290.0
    if z == 116:
        return 293.0
    if z == 117 or z == 118:
        return 294.0
    return 0.0


@always_inline
def elem_weight(slot: Int) -> Float32:
    """The average atomic weight of a slot (the IUPAC conventional values RDKit's periodic table carries)."""
    if slot == 0:
        return 1.008
    if slot == 1:
        return 10.812
    if slot == 2:
        return 12.011
    if slot == 3:
        return 14.007
    if slot == 4:
        return 15.999
    if slot == 5:
        return 18.998
    if slot == 6:
        return 28.086
    if slot == 7:
        return 30.974
    if slot == 8:
        return 32.067
    if slot == 9:
        return 35.453
    if slot == 10:
        return 78.971
    if slot == 11:
        return 79.904
    return 126.904


@always_inline
def bond_order2(bt: Int) -> Int:
    """Twice the bond order (an aromatic bond is 3: order 1.5), so valences stay integers."""
    if bt == BOND_DOUBLE:
        return 4
    if bt == BOND_TRIPLE:
        return 6
    if bt == BOND_AROMATIC:
        return 3
    return 2 if bt != BOND_QUADRUPLE else 8


# ------------------------------------------------------------------ atom reads


@always_inline
def total_h(g: IP, w: IP, l: GL, a: Int) -> Int:
    """The hydrogens on atom a: its num_hs plus its neighbours that are H atoms."""
    var h = Int(g[unsafe_offset=l.hs() + a])
    for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
        if Int(g[unsafe_offset=l.z() + Int(w[unsafe_offset=l.natom() + k])]) == 1:
            h += 1
    return h


@always_inline
def heavy_degree(g: IP, w: IP, l: GL, a: Int) -> Int:
    """The neighbours of atom a that are not H atoms (SMARTS D after RDKit's RemoveHs)."""
    var d = 0
    for k in range(Int(w[unsafe_offset=l.nlo() + a]), Int(w[unsafe_offset=l.nhi() + a])):  # small-loop(degree <= MAX_DEGREE)
        if Int(g[unsafe_offset=l.z() + Int(w[unsafe_offset=l.natom() + k])]) != 1:
            d += 1
    return d


@always_inline
def in_three_ring(w: IP, l: GL, a: Int) -> Bool:
    """Whether atom a lies on a three-membered ring: two of its neighbours are bonded to each other."""
    var lo = Int(w[unsafe_offset=l.nlo() + a])
    var hi = Int(w[unsafe_offset=l.nhi() + a])
    for i in range(lo, hi):  # small-loop(degree <= MAX_DEGREE)
        var u = Int(w[unsafe_offset=l.natom() + i])
        for j in range(i + 1, hi):
            var v = Int(w[unsafe_offset=l.natom() + j])
            for k in range(Int(w[unsafe_offset=l.nlo() + u]), Int(w[unsafe_offset=l.nhi() + u])):
                if Int(w[unsafe_offset=l.natom() + k]) == v:
                    return True
    return False


# ------------------------------------------------------------------ items (one per molecule)


def graph_check_item[IMPLICIT_H: Bool = False](m: Int, g: IP, w: IP, stat: IP, l: GL):
    """Molecule m of a caller's graph: stat[m] = GC_OK, or the first defect's code. Reads the graph and writes only
    molecule m's degree counts (nbr_lo, used as scratch here and rewritten by `adjacency_item`). `IMPLICIT_H`: the
    SMILES reader's own graph, checked before `implicit_h_item` fills the organic subset's hydrogens, where num_hs
    -1 marks such an atom, and before `chirality_item` turns the marks as written (1 .. 4) into the record's words
    (chem/smiles.mojo smiles_body); a caller's graph admits no negative num_hs and no chirality past 2."""
    var a0 = Int(g[unsafe_offset=l.atom_ptr() + m])
    var a1 = Int(g[unsafe_offset=l.atom_ptr() + m + 1])
    var b0 = Int(g[unsafe_offset=l.bond_ptr() + m])
    var b1 = Int(g[unsafe_offset=l.bond_ptr() + m + 1])
    # every molecule's ranges ascending (so no two molecules share a slot this item writes), the first from 0, the
    # last to the end of the arrays
    if a0 < 0 or a1 < a0 or a1 > l.a or b0 < 0 or b1 < b0 or b1 > l.b:
        stat[unsafe_offset=m] = Int32(GC_PTR)
        return
    if (m == 0 and (a0 != 0 or b0 != 0)) or (m == l.m - 1 and (a1 != l.a or b1 != l.b)):
        stat[unsafe_offset=m] = Int32(GC_PTR)
        return
    for a in range(a0, a1):
        if not elem_supported(Int(g[unsafe_offset=l.z() + a])):
            stat[unsafe_offset=m] = Int32(GC_ELEMENT)
            return
        var hs_floor = -1 if IMPLICIT_H else 0
        if Int(g[unsafe_offset=l.hs() + a]) < hs_floor or Int(g[unsafe_offset=l.iso() + a]) < 0:
            stat[unsafe_offset=m] = Int32(GC_HS)
            return
        var ar = Int(g[unsafe_offset=l.arom() + a])
        if ar != 0 and ar != 1:
            stat[unsafe_offset=m] = Int32(GC_AROMATIC)
            return
        var ch = Int(g[unsafe_offset=l.chi() + a])
        if ch < 0 or ch > (4 if IMPLICIT_H else CHI_CLOCKWISE):
            stat[unsafe_offset=m] = Int32(GC_CHIRALITY)
            return
        w[unsafe_offset=l.nlo() + a] = 0
    for e in range(b0, b1):
        var u = Int(g[unsafe_offset=l.bb() + e])
        var v = Int(g[unsafe_offset=l.be() + e])
        if u < a0 or u >= a1 or v < a0 or v >= a1:
            stat[unsafe_offset=m] = Int32(GC_BOND_ATOM)
            return
        if u == v:
            stat[unsafe_offset=m] = Int32(GC_SELF_BOND)
            return
        var t = Int(g[unsafe_offset=l.bt() + e])
        if t != BOND_SINGLE and t != BOND_DOUBLE and t != BOND_TRIPLE and t != BOND_AROMATIC and t != BOND_QUADRUPLE:
            stat[unsafe_offset=m] = Int32(GC_BOND_TYPE)
            return
        w[unsafe_offset=l.nlo() + u] = w[unsafe_offset=l.nlo() + u] + 1
        w[unsafe_offset=l.nlo() + v] = w[unsafe_offset=l.nlo() + v] + 1
    for a in range(a0, a1):
        if Int(w[unsafe_offset=l.nlo() + a]) > MAX_DEGREE:
            stat[unsafe_offset=m] = Int32(GC_DEGREE)
            return
    stat[unsafe_offset=m] = Int32(GC_OK)


@always_inline
def adjacency_item(m: Int, g: IP, w: IP, l: GL):
    """Molecule m's neighbour lists: degrees, their running sum from 2 * bond_ptr[m] (atoms ascending), then the
    bonds ascending appended to both ends. Each atom's list is therefore in ascending bond order."""
    var a0 = Int(g[unsafe_offset=l.atom_ptr() + m])
    var a1 = Int(g[unsafe_offset=l.atom_ptr() + m + 1])
    var b0 = Int(g[unsafe_offset=l.bond_ptr() + m])
    var b1 = Int(g[unsafe_offset=l.bond_ptr() + m + 1])
    for a in range(a0, a1):
        w[unsafe_offset=l.nhi() + a] = 0
    for e in range(b0, b1):
        var u = Int(g[unsafe_offset=l.bb() + e])
        var v = Int(g[unsafe_offset=l.be() + e])
        w[unsafe_offset=l.nhi() + u] = w[unsafe_offset=l.nhi() + u] + 1
        w[unsafe_offset=l.nhi() + v] = w[unsafe_offset=l.nhi() + v] + 1
    var run = 2 * b0
    for a in range(a0, a1):
        var d = Int(w[unsafe_offset=l.nhi() + a])
        w[unsafe_offset=l.nlo() + a] = Int32(run)
        w[unsafe_offset=l.nhi() + a] = Int32(run)  # the fill cursor; it ends at run + d
        run += d
    for e in range(b0, b1):
        var u = Int(g[unsafe_offset=l.bb() + e])
        var v = Int(g[unsafe_offset=l.be() + e])
        var cu = Int(w[unsafe_offset=l.nhi() + u])
        w[unsafe_offset=l.natom() + cu] = Int32(v)
        w[unsafe_offset=l.nbond() + cu] = Int32(e)
        w[unsafe_offset=l.nhi() + u] = Int32(cu + 1)
        var cv = Int(w[unsafe_offset=l.nhi() + v])
        w[unsafe_offset=l.natom() + cv] = Int32(u)
        w[unsafe_offset=l.nbond() + cv] = Int32(e)
        w[unsafe_offset=l.nhi() + v] = Int32(cv + 1)


@always_inline
def ring_item(m: Int, g: IP, w: IP, l: GL) -> Int:
    """Molecule m's ring bonds and ring atoms: every bond that is not a bridge lies on a cycle. The bridges come from
    one iterative depth-first search per connected component (Tarjan's low-link), started at the lowest unvisited
    atom and walking each atom's neighbours in ascending bond order; integers only. Returns the number of connected
    components (the cyclomatic number B - A + components is the ring count, RDKit's RingCount = SSSR size)."""
    var a0 = Int(g[unsafe_offset=l.atom_ptr() + m])
    var a1 = Int(g[unsafe_offset=l.atom_ptr() + m + 1])
    var b0 = Int(g[unsafe_offset=l.bond_ptr() + m])
    var b1 = Int(g[unsafe_offset=l.bond_ptr() + m + 1])
    for e in range(b0, b1):
        w[unsafe_offset=l.rbond() + e] = 1
    for a in range(a0, a1):
        w[unsafe_offset=l.disc() + a] = -1
        w[unsafe_offset=l.ratom() + a] = 0
    var timer = 0
    var components = 0
    var sbase = l.stack() + a0
    for root in range(a0, a1):
        if Int(w[unsafe_offset=l.disc() + root]) != -1:
            continue
        components += 1
        var sp = 0
        w[unsafe_offset=sbase] = Int32(root)
        w[unsafe_offset=l.disc() + root] = Int32(timer)
        w[unsafe_offset=l.low() + root] = Int32(timer)
        timer += 1
        w[unsafe_offset=l.it() + root] = w[unsafe_offset=l.nlo() + root]
        w[unsafe_offset=l.pbond() + root] = -1
        while sp >= 0:
            var u = Int(w[unsafe_offset=sbase + sp])
            var k = Int(w[unsafe_offset=l.it() + u])
            if k < Int(w[unsafe_offset=l.nhi() + u]):
                w[unsafe_offset=l.it() + u] = Int32(k + 1)
                var v = Int(w[unsafe_offset=l.natom() + k])
                var e = Int(w[unsafe_offset=l.nbond() + k])
                if e == Int(w[unsafe_offset=l.pbond() + u]):
                    continue
                if Int(w[unsafe_offset=l.disc() + v]) == -1:
                    w[unsafe_offset=l.disc() + v] = Int32(timer)
                    w[unsafe_offset=l.low() + v] = Int32(timer)
                    timer += 1
                    w[unsafe_offset=l.pbond() + v] = Int32(e)
                    w[unsafe_offset=l.it() + v] = w[unsafe_offset=l.nlo() + v]
                    sp += 1
                    w[unsafe_offset=sbase + sp] = Int32(v)
                elif Int(w[unsafe_offset=l.disc() + v]) < Int(w[unsafe_offset=l.low() + u]):
                    w[unsafe_offset=l.low() + u] = w[unsafe_offset=l.disc() + v]
            else:
                sp -= 1
                if sp >= 0:
                    var p = Int(w[unsafe_offset=sbase + sp])
                    if Int(w[unsafe_offset=l.low() + u]) < Int(w[unsafe_offset=l.low() + p]):
                        w[unsafe_offset=l.low() + p] = w[unsafe_offset=l.low() + u]
                    if Int(w[unsafe_offset=l.low() + u]) > Int(w[unsafe_offset=l.disc() + p]):
                        w[unsafe_offset=l.rbond() + Int(w[unsafe_offset=l.pbond() + u])] = 0  # a bridge
    for e in range(b0, b1):
        if Int(w[unsafe_offset=l.rbond() + e]) != 0:
            w[unsafe_offset=l.ratom() + Int(g[unsafe_offset=l.bb() + e])] = 1
            w[unsafe_offset=l.ratom() + Int(g[unsafe_offset=l.be() + e])] = 1
    return components


@always_inline
def prepare_item(m: Int, g: IP, w: IP, l: GL):
    """The adjacency and the ring flags of molecule m: what every operation reads."""
    adjacency_item(m, g, w, l)
    _ = ring_item(m, g, w, l)
